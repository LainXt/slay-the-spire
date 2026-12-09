"""Train each local policy on pre-action demonstrations or historical card offers."""

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from bench_examples import bench_examples
from canonical_ids import canonical_card_base
from expert_policy import EXPERT_FILE, evaluate_expert, fit_expert, read_examples
from local_policy import (
    AREAS, DEFAULT_POLICY_DIR, action_key, candidates, decision_keys, learned_score, phase_keys,
)

HISTORY_SUFFIXES = {".run", ".json", ".jsonl", ".zip", ".gz", ".tgz", ".tar"}


def unwrap_run_record(record):
    """Unwrap Mega Crit monthly telemetry envelopes (`{\"event\": {...}}`) into run dicts."""
    if isinstance(record, dict) and isinstance(record.get("event"), dict):
        event = record["event"]
        if "character_chosen" in event or "ascension_level" in event or "card_choices" in event:
            return event
    return record


def _iter_json_stream(stream, is_jsonl):
    if is_jsonl:
        for raw_line in stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(item, list):
                for entry in item:
                    yield unwrap_run_record(entry)
            else:
                yield unwrap_run_record(item)
        return
    try:
        records = json.loads(stream.read())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return
    if isinstance(records, list):
        for entry in records:
            yield unwrap_run_record(entry)
    else:
        yield unwrap_run_record(records)


def _archive_entry_mode(filename):
    lower = filename.lower()
    if lower.endswith((".jsonl", ".jsonl.gz")):
        return "jsonl"
    if lower.endswith((".run", ".json", ".run.gz", ".json.gz")):
        return "json"
    return None


def _is_excluded_subpath(name, exclude_subpaths):
    if not exclude_subpaths:
        return False
    norm = str(name).replace("\\", "/").casefold()
    return any(part.casefold() in norm for part in exclude_subpaths)


def history_records(path, exclude_subpaths=()):
    path = Path(path)
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file() and child.suffix.lower() in HISTORY_SUFFIXES:
                if _is_excluded_subpath(child, exclude_subpaths):
                    continue
                yield from history_records(child, exclude_subpaths=exclude_subpaths)
        return
    lower = path.name.lower()
    if lower.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(path, "r:*") as archive:
            for member in archive:
                if not member.isfile() or _is_excluded_subpath(member.name, exclude_subpaths):
                    continue
                mode = _archive_entry_mode(member.name)
                if not mode:
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                if member.name.lower().endswith(".gz"):
                    with gzip.GzipFile(fileobj=extracted) as gz_stream:
                        yield from _iter_json_stream(gz_stream, mode == "jsonl")
                else:
                    yield from _iter_json_stream(extracted, mode == "jsonl")
        return
    if lower.endswith(".zip"):
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                if entry.is_dir() or _is_excluded_subpath(entry.filename, exclude_subpaths):
                    continue
                mode = _archive_entry_mode(entry.filename)
                if not mode:
                    continue
                with archive.open(entry) as raw_stream:
                    if entry.filename.lower().endswith(".gz"):
                        with gzip.GzipFile(fileobj=raw_stream) as gz_stream:
                            yield from _iter_json_stream(gz_stream, mode == "jsonl")
                    else:
                        yield from _iter_json_stream(raw_stream, mode == "jsonl")
        return
    if lower.endswith(".gz"):
        mode = _archive_entry_mode(lower) or "json"
        with gzip.open(path, "rb") as gz_stream:
            yield from _iter_json_stream(gz_stream, mode == "jsonl")
        return
    if path.suffix.lower() == ".jsonl":
        with path.open("rb") as raw_stream:
            yield from _iter_json_stream(raw_stream, True)
        return
    yield from decode_history(path.read_bytes(), path.suffix.lower())


def decode_history(data, suffix):
    yield from _iter_json_stream(io.BytesIO(data), suffix == ".jsonl")


def card_token(card):
    if card in {"SKIP", "Singing Bowl"}:
        return {"SKIP": "skip", "Singing Bowl": "choose:singing bowl"}[card]
    return f"card:{canonical_card_base(card)}"


def historical_examples(paths):
    seen = set()
    for path in paths:
        for run in history_records(path):
            if not isinstance(run, dict) or not run.get("card_choices") or not run.get("character_chosen"):
                continue
            identity = f'{run.get("seed_played")}:{run["character_chosen"]}'
            if run.get("seed_played") is None:
                identity = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
            if identity in seen:
                continue
            seen.add(identity)
            for choice in run["card_choices"]:
                if "picked" not in choice or "not_picked" not in choice or "floor" not in choice:
                    continue
                picked = card_token(choice["picked"])
                options = {card_token(card) for card in choice["not_picked"]} | {picked}
                # Combat card rewards are skippable. Some events that also log
                # card_choices force a pick, so do not infer Skip there.
                index = int(choice["floor"]) - 1
                rooms = run.get("path_per_floor", [])
                if 0 <= index < len(rooms) and rooms[index] in {"M", "E", "B"}:
                    options.add("skip")
                if len(options) > 1:
                    keys = phase_keys(run["character_chosen"], "CARD_REWARD", choice["floor"])
                    yield "deckbuilding", identity, keys, options, picked


def demonstration_examples(paths):
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("kind", "choice") != "choice":
                    continue
                state = record["state"]
                area = state.get("decision", {}).get("area")
                if area not in AREAS or not state.get("ready_for_command"):
                    continue
                options = candidates(state)
                chosen = next((option for option in options if action_key(option) == action_key(record["action"])), None)
                if chosen is None:
                    raise ValueError(f"{path}:{number}: recorded action was unavailable")
                tokens = {option["token"] for option in options}
                if len(tokens) > 1:
                    yield area, str(record.get("episode", path)), decision_keys(state), tokens, chosen["token"]


def fit(examples):
    picked = defaultdict(Counter)
    offered = defaultdict(Counter)
    for _, _, keys, options, selected in examples:
        for key in keys:
            offered[key].update(options)
            picked[key][selected] += 1
    return {key: {token: [picked[key][token], count] for token, count in sorted(bucket.items())}
            for key, bucket in sorted(offered.items())}


def evaluate(examples):
    episodes = sorted({example[1] for example in examples}, key=lambda seed: hashlib.sha256(seed.encode()).digest())
    if len(episodes) < 2:
        return {"held_out_episodes": 0, "total": 0, "scored": 0, "correct": 0}
    held_out = set(episodes[:max(1, len(episodes) // 5)])
    model = fit(example for example in examples if example[1] not in held_out)
    report = {"held_out_episodes": len(held_out), "total": 0, "scored": 0, "correct": 0}
    for _, episode, keys, options, picked in examples:
        if episode not in held_out:
            continue
        report["total"] += 1
        scores = [(score, token) for token in options if (score := learned_score(model, keys, token)) is not None]
        if scores:
            report["scored"] += 1
            report["correct"] += max(scores)[1] == picked
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area", choices=(*AREAS, "all"), default="all")
    parser.add_argument("--history", type=Path, action="append", default=[], help="Run-history file, directory, or ZIP.")
    parser.add_argument("--trace", type=Path, action="append", default=[], help="Decision demonstrations in JSONL.")
    parser.add_argument("--bench", type=Path, action="append", default=[], help="Public sts-bench HTML report or directory.")
    parser.add_argument("--expert", type=Path, action="append", default=[], help="Sourced expert comparisons in JSONL.")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_POLICY_DIR)
    args = parser.parse_args()
    if not args.history and not args.trace and not args.bench and not args.expert:
        parser.error("Supply at least one --history, --trace, --bench, or --expert input.")
    examples = defaultdict(list)
    for example in historical_examples(args.history):
        examples[example[0]].append(example)
    for example in demonstration_examples(args.trace):
        examples[example[0]].append(example)
    for example in bench_examples(args.bench):
        examples[example[0]].append(example)
    written = 0
    if args.expert:
        rows = [row for row in read_examples(args.expert) if args.area in {"all", row["area"]}]
        if rows:
            path = args.outdir / EXPERT_FILE
            comparisons = fit_expert(rows)
            trained_count = len(comparisons)
            if args.area != "all" and path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
                comparisons = [row for row in existing["comparisons"] if row["area"] != args.area] + comparisons
            report = evaluate_expert(rows)
            data = {"version": 1, "comparisons": comparisons}
            write_model(path, data)
            print(f'Expert: {len(rows)} examples, {trained_count} comparisons, '
                  f'evidence {dict(Counter(row["evidence"] for row in rows))}, held-out {report} -> {path}')
            written += 1
    for area in AREAS if args.area == "all" else (args.area,):
        training = examples[area]
        if not training:
            continue
        data = {"version": 1, "area": area, "examples": len(training), "evaluation": evaluate(training), "counts": fit(training)}
        path = args.outdir / f"{area}.json"
        write_model(path, data)
        print(f'{area}: {len(training)} examples, held-out {data["evaluation"]} -> {path}')
        written += 1
    if not written:
        parser.exit(1, "No policies were trained.\n")


def write_model(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    main()
