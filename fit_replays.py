"""Fit a small card-preference update from matched, same-seed A20 gameplay traces."""

import argparse
import json
import math
from pathlib import Path

from heart_policy import choice_features, context_from_state, linear_score
from train_policy import write_model


def resources(state):
    return (state["max_hp"], state["gold"], state["keys"], [p["id"] for p in state["potions"]],
            [(r["id"], r.get("counter")) for r in state["relics"]])


def sample_segment(path, start, end):
    if end <= start:
        raise ValueError("Checkpoint must follow the card reward.")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    picks = [i for i, r in enumerate(rows) if r["kind"] == "choice" and r["state"]["floor"] == start
             and r["state"]["screen_type"] == "CARD_REWARD"]
    if len(picks) != 1:
        raise ValueError(f"{path}: expected one card reward at floor {start}")
    index = picks[0]
    pick = rows[index]
    before = pick["state"]
    if before["ascension_level"] != 20 or before["decision"]["area"] != "deckbuilding":
        raise ValueError("Expected a permanent A20 card reward.")
    option = pick["token"]
    if option.startswith("card:"):
        card = before["screen_state"]["cards"][pick["action"]["index"]]
        option = "card:" + card["id"] + ("+" if card["upgrades"] else "")
    elif option != "skip":
        raise ValueError(f"Unsupported card choice: {option}")
    offers = [(c["id"], c["upgrades"]) for c in before["screen_state"]["cards"]]
    opening = (before["seed"], before["class"], before["current_hp"], resources(before),
               before["decision"]["context"]["deck"], offers, before["screen_state"].get("skip_available"))
    choices = []
    for row in rows[index + 1:]:
        state = row["state"]
        if state["seed"] != before["seed"] or state["class"] != before["class"]:
            break
        if state["floor"] == end and row["kind"] in {"fight", "combat_pause"}:
            enemies = [(m["id"], m["max_hp"]) for m in state["combat"]["monsters"]]
            checkpoint = (state["room_type"], enemies, resources(state))
            return before, opening, choices, checkpoint, option, state["current_hp"]
        if row["kind"] != "choice" and row["kind"] != "fight":
            break
        if row["kind"] == "choice":
            choices.append((state["floor"], state["screen_type"], row["token"], row["action"]))
        else:
            choices.append((state["floor"], [m["id"] for m in state["combat"]["monsters"]]))
    raise ValueError(f"{path}: no uninterrupted segment to combat on floor {end}")


def fit_pairs(model, pairs):
    weights = dict(model["cards"])
    evidence = list(model.get("replay_training", {}).get("pairs", []))
    used = set(model.get("test_seed_ids", [])) | {item["seed"] for item in evidence}
    for left, right, start, end in pairs:
        a, b = [sample_segment(Path(p), int(start), int(end)) for p in (left, right)]
        before = a[0]
        seed = str(before["seed"])
        if seed in used:
            raise ValueError("Repeated training seed or a seed reserved for evaluation.")
        if a[1:4] != b[1:4]:
            raise ValueError("Starting states, later choices, encounters or checkpoint resources differ.")
        if a[4] == b[4] or a[5] == b[5]:
            raise ValueError("The pair has no distinct choice with a checkpoint HP preference.")
        better, worse = (a, b) if a[5] > b[5] else (b, a)
        deck_ctx = context_from_state(before)
        features = [choice_features("cards", segment[4], before["class"], int(start), deck_context=deck_ctx) for segment in (better, worse)]
        margin = linear_score(weights, features[0]) - linear_score(weights, features[1])
        # One bounded logistic update per seed. HP determines direction, not weight.
        step = .05 / (1 + math.exp(max(-60, min(60, margin))))
        for key in features[0].keys() | features[1].keys():
            weights[key] = weights.get(key, 0) + step * (features[0].get(key, 0) - features[1].get(key, 0))
        used.add(seed)
        evidence.append({"seed": seed, "floor": int(start), "checkpoint_floor": int(end),
                         "preferred": better[4], "other": worse[4], "checkpoint_hp": [better[5], worse[5]]})
    return {**model, "cards": weights, "parent_evaluation": model.get("evaluation"), "evaluation": {},
            "replay_training": {"objective": "HP entering a matched fight", "pairs": evidence}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--pair", action="append", nargs=4, required=True, metavar=("LEFT", "RIGHT", "PICK", "CHECKPOINT"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.parent.resolve():
        parser.error("Choose a separate output for the experimental fit.")
    fitted = fit_pairs(json.loads(args.parent.read_text(encoding="utf-8")), args.pair)
    write_model(args.out, fitted)
    print(json.dumps(fitted["replay_training"], indent=2))
