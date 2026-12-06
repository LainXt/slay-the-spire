"""Replay logged out-of-combat decisions and summarize actual fight outcomes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from expert_policy import load_expert
from local_policy import DEFAULT_POLICY_DIR, action_key, choose_action, load_policies


def review(path, models, expert):
    episodes = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            state = row["state"]
            run = episodes.setdefault(row["episode"], {
                "class": state.get("class"), "ascension": state.get("ascension_level"),
                "seed": str(state["seed"]) if "seed" in state else None, "choices": 0, "changes": [], "fights": [],
                "pauses": [], "decision_pauses": [], "result": None,
            })
            run["last_floor"] = state.get("floor")
            run["last_keys"] = state.get("keys")
            kind = row.get("kind")
            if kind != "stop":
                run["result"] = None
            if kind == "choice":
                run["choices"] += 1
                choice = choose_action(state, models, expert)
                if not choice or action_key(choice[0]) != action_key(row["action"]):
                    run["changes"].append({"floor": state["floor"], "screen": state["screen_type"],
                                           "played": row["token"], "candidate": choice[0]["token"] if choice else None})
            elif kind == "fight":
                run["fights"].append({"floor": state["floor"], "seconds": row["seconds"],
                                      "enemies": [m["id"] for m in state["combat"]["monsters"]],
                                      "hp_before": state["current_hp"], "hp_after": row["hp_after"]})
            elif kind == "combat_pause":
                run["pauses"].append({"floor": state["floor"], "reason": row["error"], "seconds": row["seconds"]})
            elif kind == "decision_pause":
                choice = choose_action(state, models, expert)
                run["decision_pauses"].append({"floor": state["floor"], "screen": state["screen_type"],
                                               "candidate": choice[0]["token"] if choice else None})
            elif kind == "stop":
                run["result"] = row["result"]
    return list(episodes.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="One autoplay JSONL file, or a directory of live*.jsonl traces.")
    parser.add_argument("--policy-dir", type=Path, default=DEFAULT_POLICY_DIR)
    parser.add_argument("--heart", type=Path, help="Try alternative A20 weights on the recorded choices.")
    parser.add_argument("--expert-mode", choices=("nosl", "sl", "all", "off"), default="nosl")
    args = parser.parse_args()
    models = load_policies(args.policy_dir, args.heart)
    expert = load_expert(args.policy_dir, args.expert_mode)
    if args.trace.is_dir():
        paths = sorted(args.trace.glob("live*.jsonl"))
        if not paths:
            parser.error("No live*.jsonl traces found in the directory.")
        started = perf_counter()
        choices = changes = pauses = supported = 0
        for path in paths:
            for run in review(path, models, expert):
                choices += run["choices"]
                changes += len(run["changes"])
                pauses += len(run["decision_pauses"])
                supported += sum(p["candidate"] is not None for p in run["decision_pauses"])
                for change in run["changes"]:
                    print(f'{path.name}  F{change["floor"]} {change["screen"]}  '
                          f'{change["played"]} -> {change["candidate"]}')
                for pause in run["decision_pauses"]:
                    print(f'{path.name}  F{pause["floor"]} {pause["screen"]}  '
                          f'paused -> {pause["candidate"]}')
        print(f'{len(paths)} traces, {choices} recorded choices, {changes} changed, '
              f'{supported}/{pauses} recorded decision pauses now have a choice, '
              f'{perf_counter() - started:.3f}s')
    else:
        report = review(args.trace, models, expert)
        print(json.dumps(report, ensure_ascii=False, indent=2))
