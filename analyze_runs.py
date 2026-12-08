"""Analyze win rates, floor reach, act clears, and lethal fights across STS1 run logs."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

from agent import normalize_character
from evaluate import acts_cleared_for
from train_policy import history_records


DEFAULT_STEAM_RUNS = Path(r"D:\steam\steamapps\common\SlayTheSpire\runs")


def default_apotheosis_runs_dir():
    base = os.environ.get("APOTHEOSIS_HOME")
    if not base:
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Apotheosis"
    return Path(base).expanduser() / "runs" / "bridge"


def _is_heart_victory(run):
    if run.get("victory") is not True:
        return False
    fights = run.get("damage_taken") or []
    if fights and isinstance(fights[-1], dict) and fights[-1].get("enemies") == "The Heart":
        return True
    floor = run.get("floor_reached") or run.get("floor") or 0
    return isinstance(floor, int) and floor >= 56


def _normalize_run_history(run, source="runs"):
    character = run.get("character_chosen") or run.get("character") or run.get("class") or "UNKNOWN"
    ascension = run.get("ascension_level")
    if ascension is None:
        ascension = run.get("ascension")
    floor = run.get("floor_reached")
    if not isinstance(floor, int):
        floor = run.get("floor") if isinstance(run.get("floor"), int) else 0
    victory = run.get("victory")
    heart_victory = _is_heart_victory(run)
    killed_by = run.get("killed_by")
    if not killed_by and victory is False:
        fights = run.get("damage_taken") or []
        if fights and isinstance(fights[-1], dict):
            killed_by = fights[-1].get("enemies")
    return {
        "source": source,
        "character": str(character),
        "ascension": ascension if isinstance(ascension, int) else None,
        "seed": str(run.get("seed_played") or run.get("seed") or ""),
        "floor": floor,
        "victory": victory if isinstance(victory, bool) else None,
        "heart_victory": bool(heart_victory),
        "killed_by": str(killed_by) if killed_by else None,
        "stalled": None,
        "acts_cleared": acts_cleared_for(floor, victory),
    }


def load_run_history_records(path, source="runs"):
    """Load standard .run / .json.gz / .jsonl(.gz) / .zip / .tar.gz records."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    seen = set()
    for run in history_records(path):
        if not isinstance(run, dict):
            continue
        if not any(k in run for k in ("character_chosen", "floor_reached", "victory", "damage_taken")):
            continue
        rec = _normalize_run_history(run, source=source)
        dedupe_key = (rec["seed"], rec["character"], rec["floor"], rec["victory"]) if rec["seed"] else None
        if dedupe_key is not None:
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
        records.append(rec)
    return records


def _parse_autoplay_trace(path):
    """Parse one autoplay JSONL trace into per-episode normalized run records."""
    episodes = {}
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            ep_id = row.get("episode") or path.stem
            state = row.get("state") or {}
            ep = episodes.setdefault(ep_id, {
                "source": "trace",
                "character": state.get("class") or "UNKNOWN",
                "ascension": state.get("ascension_level"),
                "seed": str(state.get("seed") or ""),
                "floor": 0,
                "victory": None,
                "heart_victory": False,
                "killed_by": None,
                "stalled": None,
                "last_enemies": None,
            })
            if state.get("class"):
                ep["character"] = state["class"]
            if isinstance(state.get("ascension_level"), int):
                ep["ascension"] = state["ascension_level"]
            if state.get("seed") is not None:
                ep["seed"] = str(state["seed"])
            floor = state.get("floor")
            if isinstance(floor, int) and floor > ep["floor"]:
                ep["floor"] = floor
            kind = row.get("kind")
            if kind in {"fight", "combat_pause"}:
                monsters = (state.get("combat") or {}).get("monsters") or []
                enemies = [m.get("id") or m.get("name") for m in monsters if isinstance(m, dict) and (m.get("id") or m.get("name"))]
                if enemies:
                    ep["last_enemies"] = " + ".join(enemies)
            elif kind == "stop":
                result = row.get("result") or {}
                res_floor = result.get("floor")
                if isinstance(res_floor, int) and res_floor > ep["floor"]:
                    ep["floor"] = res_floor
                if "victory" in result and isinstance(result["victory"], bool):
                    ep["victory"] = result["victory"]
                if result.get("a20_heart_victory"):
                    ep["heart_victory"] = True
                if result.get("stalled"):
                    ep["stalled"] = str(result["stalled"])
    out = []
    for ep in episodes.values():
        if ep["victory"] is False and not ep["killed_by"] and ep["last_enemies"]:
            ep["killed_by"] = ep["last_enemies"]
        ep["acts_cleared"] = acts_cleared_for(ep["floor"], ep["victory"])
        ep.pop("last_enemies", None)
        out.append(ep)
    return out


def _parse_eval_summary(path):
    records = []
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict) or "seed" not in row:
                continue
            floor = row.get("floor") if isinstance(row.get("floor"), int) else 0
            victory = row.get("victory") if isinstance(row.get("victory"), bool) else None
            records.append({
                "source": "evaluate",
                "character": row.get("character") or "UNKNOWN",
                "ascension": row.get("ascension") if isinstance(row.get("ascension"), int) else None,
                "seed": str(row.get("seed") or ""),
                "floor": floor,
                "victory": victory,
                "heart_victory": bool(row.get("a20_heart_victory")),
                "killed_by": None,
                "stalled": row.get("stalled") or row.get("error"),
                "acts_cleared": acts_cleared_for(floor, victory),
            })
    return records


def load_trace_records(path):
    """Load autoplay JSONL traces or evaluate.py summary.jsonl from a file or directory."""
    path = Path(path)
    if not path.exists():
        return []
    if path.is_file():
        return _parse_eval_summary(path) if path.name == "summary.jsonl" else _parse_autoplay_trace(path)
    records = []
    for summary in sorted(path.rglob("summary.jsonl")):
        records.extend(_parse_eval_summary(summary))
    for trace in sorted(path.glob("*.jsonl")):
        if trace.name == "summary.jsonl":
            continue
        records.extend(_parse_autoplay_trace(trace))
    return records


def _parse_apotheosis_json(data):
    if not isinstance(data, dict):
        return None
    if any(k in data for k in ("character_chosen", "damage_taken")):
        return _normalize_run_history(data, source="apotheosis")
    floor = data.get("floor") if isinstance(data.get("floor"), int) else data.get("floor_reached")
    victory = data.get("victory")
    if floor is None and victory is None:
        return None
    floor = floor if isinstance(floor, int) else 0
    character = data.get("character") or data.get("class") or "IRONCLAD"
    ascension = data.get("ascension") if isinstance(data.get("ascension"), int) else data.get("ascension_level", 20)
    heart_win = bool(data.get("heart_victory") or data.get("a20_heart_victory") or (victory is True and floor >= 56))
    return {
        "source": "apotheosis",
        "character": str(character),
        "ascension": ascension if isinstance(ascension, int) else 20,
        "seed": str(data.get("seed") or ""),
        "floor": floor,
        "victory": victory if isinstance(victory, bool) else None,
        "heart_victory": heart_win,
        "killed_by": str(data["killed_by"]) if data.get("killed_by") else None,
        "stalled": str(data["error"]) if data.get("error") else None,
        "acts_cleared": acts_cleared_for(floor, victory),
    }


def load_apotheosis_records(path):
    """Load run result files from Apotheosis runs/bridge directory."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".jsonl", ".run"})
    for file_path in files:
        suffix = file_path.suffix.lower()
        if suffix == ".jsonl":
            last_rec = None
            with file_path.open(encoding="utf-8", errors="replace") as handle:
                for raw in handle:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        parsed = _parse_apotheosis_json(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                    if parsed is not None:
                        last_rec = parsed
            if last_rec is not None:
                records.append(last_rec)
        else:
            try:
                data = json.loads(file_path.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            parsed = _parse_apotheosis_json(data)
            if parsed is not None:
                records.append(parsed)
    return records


def _aggregate_group(records):
    n = len(records)
    if n == 0:
        return {
            "runs": 0,
            "wins": 0,
            "win_rate": 0.0,
            "heart_wins": 0,
            "heart_win_rate": 0.0,
            "mean_floor": 0.0,
            "act1_clear_rate": 0.0,
            "act2_clear_rate": 0.0,
            "act3_clear_rate": 0.0,
            "stalls": 0,
            "top_killers": [],
        }
    wins = sum(r["victory"] is True for r in records)
    heart_wins = sum(bool(r["heart_victory"]) for r in records)
    killers = Counter(r["killed_by"] for r in records if r.get("killed_by") and r["victory"] is not True)
    return {
        "runs": n,
        "wins": wins,
        "win_rate": round(wins / n, 4),
        "heart_wins": heart_wins,
        "heart_win_rate": round(heart_wins / n, 4),
        "mean_floor": round(sum(r["floor"] for r in records) / n, 2),
        "act1_clear_rate": round(sum(r["acts_cleared"] >= 1 for r in records) / n, 4),
        "act2_clear_rate": round(sum(r["acts_cleared"] >= 2 for r in records) / n, 4),
        "act3_clear_rate": round(sum(r["acts_cleared"] >= 3 for r in records) / n, 4),
        "stalls": sum(bool(r.get("stalled")) for r in records),
        "top_killers": [{"enemy": enemy, "deaths": count} for enemy, count in killers.most_common(5)],
    }


def summarize_records(records, *, ascension=None, character=None):
    filtered = []
    for rec in records:
        if ascension is not None and rec.get("ascension") != ascension:
            continue
        if character is not None and rec.get("character") != character:
            continue
        filtered.append(rec)
    by_char = defaultdict(list)
    for rec in filtered:
        by_char[rec["character"]].append(rec)
    return {
        "overall": _aggregate_group(filtered),
        "by_character": {char: _aggregate_group(rows) for char, rows in sorted(by_char.items())},
    }


def format_report(summary):
    overall = summary["overall"]
    lines = [
        f"Total runs: {overall['runs']} | Wins: {overall['wins']} ({overall['win_rate']*100:.1f}%) | "
        f"Heart wins: {overall['heart_wins']} ({overall['heart_win_rate']*100:.1f}%) | "
        f"Mean floor: {overall['mean_floor']:.2f} | Stalls: {overall['stalls']}",
        f"Act clears: Act1 {overall['act1_clear_rate']*100:.1f}% | "
        f"Act2 {overall['act2_clear_rate']*100:.1f}% | Act3 {overall['act3_clear_rate']*100:.1f}%",
    ]
    if summary["by_character"]:
        lines.append("")
        lines.append("Per-character breakdown:")
        for char, stats in summary["by_character"].items():
            lines.append(
                f"  {char:<11} runs={stats['runs']:<4} win={stats['win_rate']*100:5.1f}% "
                f"heart={stats['heart_win_rate']*100:5.1f}% floor={stats['mean_floor']:5.2f} "
                f"A1={stats['act1_clear_rate']*100:5.1f}% A2={stats['act2_clear_rate']*100:5.1f}% "
                f"A3={stats['act3_clear_rate']*100:5.1f}%"
            )
    if overall["top_killers"]:
        killers_str = ", ".join(f"{k['enemy']} ({k['deaths']})" for k in overall["top_killers"])
        lines.append(f"\nTop lethal fights: {killers_str}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, action="append", default=[],
                        help="Steam runs directory, .run files, or .jsonl.gz archive.")
    parser.add_argument("--traces", type=Path, action="append", default=[],
                        help="Autoplay JSONL trace or evaluate output directory.")
    parser.add_argument("--apotheosis", type=Path, nargs="?", const=default_apotheosis_runs_dir(), default=None,
                        help="Apotheosis runs/bridge directory (defaults to %%LOCALAPPDATA%%\\Apotheosis\\runs\\bridge).")
    parser.add_argument("--include-steam", action="store_true",
                        help=f"Include default Steam runs directory ({DEFAULT_STEAM_RUNS}).")
    parser.add_argument("--ascension", type=int, default=None, help="Filter to a specific ascension level (e.g. 20).")
    parser.add_argument("--character", default=None, help="Filter to one character (ironclad, silent, defect, watcher).")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    args = parser.parse_args()

    character = normalize_character(args.character) if args.character else None
    records = []
    if args.include_steam:
        records.extend(load_run_history_records(DEFAULT_STEAM_RUNS, source="steam"))
    for path in args.runs:
        records.extend(load_run_history_records(path, source="runs"))
    for path in args.traces:
        records.extend(load_trace_records(path))
    if args.apotheosis is not None:
        records.extend(load_apotheosis_records(args.apotheosis))

    if not args.include_steam and not args.runs and not args.traces and args.apotheosis is None:
        # Sensible default: inspect Apotheosis bridge logs + local training-data traces if present.
        apoth_dir = default_apotheosis_runs_dir()
        if apoth_dir.exists():
            records.extend(load_apotheosis_records(apoth_dir))
        local_traces = Path("training-data")
        if local_traces.exists():
            records.extend(load_trace_records(local_traces))

    summary = summarize_records(records, ascension=args.ascension, character=character)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_report(summary))


if __name__ == "__main__":
    main()
