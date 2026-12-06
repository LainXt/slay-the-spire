"""Train each local policy on pre-action demonstrations or historical card offers."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from bench_examples import bench_examples
from expert_policy import EXPERT_FILE, evaluate_expert, fit_expert, read_examples
from local_policy import (
    AREAS, DEFAULT_POLICY_DIR, action_key, candidates, decision_keys, learned_score, phase_keys,
)


def history_records(path):
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file() and child.suffix.lower() in {".run", ".json", ".jsonl", ".zip"}:
                yield from history_records(child)
        return
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                if Path(entry.filename).suffix.lower() in {".run", ".json", ".jsonl"}:
                    yield from decode_history(archive.read(entry), Path(entry.filename).suffix.lower())
        return
    yield from decode_history(path.read_bytes(), path.suffix.lower())


def decode_history(data, suffix):
    if suffix == ".jsonl":
        yield from (json.loads(line) for line in data.splitlines() if line.strip())
    else:
        records = json.loads(data)
        yield from records if isinstance(records, list) else [records]


def card_token(card):
    if card in {"SKIP", "Singing Bowl"}:
        return {"SKIP": "skip", "Singing Bowl": "choose:singing bowl"}[card]
    return f"card:{card}"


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
