"""Fit and evaluate lightweight policies on public A20 Heart-winning run records."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from itertools import chain
import math
from pathlib import Path
import random

from heart_policy import choice_features, linear_score
from train_policy import history_records, write_model
from local_policy import DEFAULT_POLICY_DIR


STARTER_DECKS = {
    "IRONCLAD": {"Strike_R": 5, "Defend_R": 4, "Bash": 1},
    "THE_SILENT": {"Strike_G": 5, "Defend_G": 5, "Neutralize": 1, "Survivor": 1},
    "DEFECT": {"Strike_B": 4, "Defend_B": 4, "Zap": 1, "Dualcast": 1},
    "WATCHER": {"Strike_P": 4, "Defend_P": 4, "Eruption": 1, "Vigilance": 1},
}


def base_card_id(card):
    return card.partition("+")[0]


def reward_token(card):
    if card in {"SKIP", "Singing Bowl", "SingingBowl"}:
        return "skip"
    return "card:" + card


def reconstruct_state_at_floor(run, floor):
    """Approximate the player's deck, relics, and current act boss right before a decision on `floor`."""
    character = run["character_chosen"]
    deck = Counter(STARTER_DECKS.get(character, ()))
    if run.get("ascension_level", 0) >= 10:
        deck["AscendersBane"] += 1

    neow = run.get("neow_bonus_log") or {}
    for card in neow.get("cardsObtained") or ():
        deck[base_card_id(card)] += 1
    for card in neow.get("cardsRemoved") or ():
        cid = base_card_id(card)
        if deck[cid] > 0:
            deck[cid] -= 1
    for card in neow.get("cardsTransformed") or ():
        cid = base_card_id(card)
        if deck[cid] > 0:
            deck[cid] -= 1

    for choice in run.get("card_choices") or ():
        if int(choice.get("floor", 999)) < floor and choice.get("picked") not in {"SKIP", "Singing Bowl", "SingingBowl", None}:
            deck[base_card_id(choice["picked"])] += 1

    for card, p_floor in zip(run.get("items_purged") or (), run.get("items_purged_floors") or ()):
        if int(p_floor) < floor:
            cid = base_card_id(card)
            if deck[cid] > 0:
                deck[cid] -= 1

    for event in run.get("event_choices") or ():
        if int(event.get("floor", 999)) >= floor:
            continue
        for card in event.get("cards_obtained") or ():
            deck[base_card_id(card)] += 1
        for card in event.get("cards_removed") or ():
            cid = base_card_id(card)
            if deck[cid] > 0:
                deck[cid] -= 1

    deck = Counter({k: v for k, v in deck.items() if v > 0})
    relics = set(neow.get("relicsObtained") or ())
    relics.update(r["key"] for r in (run.get("relics_obtained") or ()) if int(r.get("floor", 999)) < floor)
    relics.update(
        r.get("picked") for f, r in zip((17, 34), run.get("boss_relics") or ())
        if f < floor and r.get("picked")
    )

    act_boss = None
    boss_floor = 16 if floor <= 16 else 33 if floor <= 33 else 50
    for fight in run.get("damage_taken") or ():
        if int(fight.get("floor", -1)) == boss_floor:
            act_boss = fight.get("enemies")
            break
    return {"deck": deck, "relics": relics, "act_boss": act_boss}


def samples(run):
    character = run["character_chosen"]
    rooms = run["path_per_floor"]
    for choice in run["card_choices"]:
        floor = int(choice["floor"])
        if not 0 < floor <= len(rooms) or rooms[floor - 1] not in {"B", "M", "E"}:
            continue
        chosen = reward_token(choice["picked"])
        tokens = sorted({chosen, "skip", *(reward_token(c) for c in choice["not_picked"])})
        if len(tokens) > 1:
            ctx = reconstruct_state_at_floor(run, floor)
            yield "cards", chosen, {t: choice_features("cards", t, character, floor, deck_context=ctx) for t in tokens}

    ruby = False
    for choice in sorted(run["campfire_choices"], key=lambda c: c["floor"]):
        floor = int(choice["floor"])
        chosen = choice["key"].lower()
        tokens = {"smith", "rest"} if ruby else {"smith", "rest", "recall"}
        ruby |= chosen == "recall"
        if not 2 <= floor <= len(run["current_hp_per_floor"]) or chosen not in tokens:
            continue
        ctx = reconstruct_state_at_floor(run, floor)
        if ctx["relics"] & {"Coffee Dripper", "Fusion Hammer", "Eternal Feather", "Shovel", "Peace Pipe", "Girya",
                            "Mark of the Bloom"}:
            continue
        hp = run["current_hp_per_floor"][floor - 2] / max(1, run["max_hp_per_floor"][floor - 2])
        yield "camp", chosen, {t: choice_features("camp", t, character, floor, hp, deck_context=ctx) for t in sorted(tokens)}


def fit(rows, epochs=30):
    weights = defaultdict(float)
    rng = random.Random(20)
    rows = list(rows)
    for epoch in range(epochs):
        rng.shuffle(rows)
        rate = .08 / math.sqrt(epoch + 1)
        for chosen, options in rows:
            scores = {t: linear_score(weights, features) for t, features in options.items()}
            top = max(scores.values())
            masses = {t: math.exp(s - top) for t, s in scores.items()}
            total = sum(masses.values())
            for token, features in options.items():
                error = (token == chosen) - masses[token] / total
                for feature, value in features.items():
                    weights[feature] += rate * error * value
        for feature in weights:
            weights[feature] *= .995
    return {key: round(value, 6) for key, value in sorted(weights.items())}


def winning_episodes(runs):
    episodes = {}
    for run in runs:
        fights = run.get("damage_taken") or []
        if (run.get("ascension_level") == 20 and run.get("victory") is True and fights
                and fights[-1]["enemies"] == "The Heart" and not any(run.get(k) for k in
                    ("is_daily", "is_trial", "is_endless")) and run.get("seed_played") is not None):
            identity = str(run["seed_played"]), run["character_chosen"]
            if identity not in episodes:
                episodes[identity] = list(samples(run))
    return episodes


def held_out_seeds(seeds):
    ordered = sorted(seeds, key=lambda seed: hashlib.sha256(seed.encode()).digest())
    return set(ordered[:len(ordered) // 5])


def train(runs, extra_runs=(), reference=None):
    episodes = winning_episodes(runs)
    original_seeds = {seed for seed, _ in episodes}
    if len(original_seeds) < 5:
        raise ValueError("Need at least five separate A20 Heart-winning seeds.")
    held = held_out_seeds(original_seeds)
    for identity, rows in winning_episodes(extra_runs).items():
        episodes.setdefault(identity, rows)
    extra_seeds = {seed for seed, _ in episodes} - original_seeds
    held.update(held_out_seeds(extra_seeds))
    model = {"version": 1, "source": "MaT1g3R/Slay-the-Spire-data public run history",
             "sl_status": "not documented per run; sample contains NoSL unknown",
             "target": "ascension 20, final recorded enemy The Heart, victory",
             "episodes": len(episodes), "held_out_seeds": len(held), "test_seed_ids": sorted(held),
             "characters": dict(Counter(c for _, c in episodes)), "evaluation": {}}
    for task in ("camp", "cards"):
        training, test = [], []
        for (seed, _), rows in episodes.items():
            (test if seed in held else training).extend((t, opts) for name, t, opts in rows if name == task)
        if not test or not training:
            raise ValueError(f"No train/test examples for {task}")
        weights = fit(training)
        hits = sum(max(opts, key=lambda t: linear_score(weights, opts[t])) == chosen for chosen, opts in test)
        picked = Counter(chosen for chosen, _ in training)
        offered = Counter(t for _, opts in training for t in opts)
        baseline = sum(max(opts, key=lambda t: (picked[t]+1)/(offered[t]+2)) == chosen for chosen, opts in test)
        model["evaluation"][task] = {"train": len(training), "test": len(test), "correct": hits,
                                     "pick_rate_correct": baseline}
        if reference is not None:
            model["evaluation"][task]["reference_correct"] = sum(
                max(opts, key=lambda t: linear_score(reference[task], opts[t])) == chosen
                for chosen, opts in test)
        model[task] = weights
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, action="append", required=True)
    parser.add_argument("--extra-history", type=Path, action="append", default=[],
                        help="Additional sources. Keep the original seeds in their existing split.")
    parser.add_argument("--reference", type=Path, help="Score previous weights on the same held-out decisions.")
    parser.add_argument("--out", type=Path, default=DEFAULT_POLICY_DIR / "heart.json")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    model = train(chain.from_iterable(map(history_records, args.history)),
                  chain.from_iterable(map(history_records, args.extra_history)), reference)
    write_model(args.out, model)
    print(model["episodes"], model["characters"], model["evaluation"])
