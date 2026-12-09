"""Filter and fit lightweight multi-character policies on A20 Heart-winning run records."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from itertools import chain
import math
from pathlib import Path
import random

from canonical_ids import (
    STARTER_DECKS, STARTER_RELICS, STARTER_RELIC_UPGRADES, VALID_CHARACTERS,
    canonical_boss_id, canonical_card_base, canonical_card_id, canonical_relic_id,
)
from heart_policy import choice_features, linear_score, task_weights_for
from local_policy import DEFAULT_POLICY_DIR
from run_strategy import ENERGY_RELICS, POTION_SHOP_VALUE, RELIC_SHOP_VALUE
from train_policy import history_records, write_model


def base_card_id(card):
    return canonical_card_base(card)


def reward_token(card):
    if card in {"SKIP", "Singing Bowl", "SingingBowl"}:
        return "skip"
    return "card:" + canonical_card_id(card)


def filter_reason(
    run,
    *,
    strict_quality=False,
    min_playtime=300,
    max_playtime=86400,
    min_timestamp=None,
    allow_seeded=False,
    no_mods=False,
    characters=None,
):
    """Return None if `run` is a qualifying A20 Heart victory, else a short rejection reason."""
    if not isinstance(run, dict):
        return "not_dict"
    character = run.get("character_chosen")
    if character not in VALID_CHARACTERS:
        return "invalid_character"
    if characters and character not in characters:
        return "character_filtered"
    if run.get("ascension_level") != 20:
        return "not_a20"
    if run.get("victory") is not True:
        return "not_victory"
    if any(run.get(k) for k in ("is_daily", "is_trial", "is_endless")):
        return "special_mode"
    if run.get("seed_played") is None:
        return "missing_seed"
    fights = run.get("damage_taken") or []
    if not fights or fights[-1].get("enemies") != "The Heart":
        return "not_heart"
    if strict_quality:
        if not allow_seeded and run.get("chose_seed") is True:
            return "seeded"
        if run.get("is_prod") is False:
            return "not_prod"
        if no_mods and run.get("mods"):
            return "modded"
        playtime = run.get("playtime")
        if isinstance(playtime, (int, float)):
            if min_playtime and playtime < min_playtime:
                return "playtime_too_short"
            if max_playtime and playtime > max_playtime:
                return "playtime_too_long"
    if min_timestamp is not None:
        ts = run.get("timestamp")
        if not isinstance(ts, (int, float)) or ts < min_timestamp:
            return "too_old"
    return None


def reconstruct_state_at_floor(run, floor):
    """Approximate the player's deck, relics, and canonical act boss right before a decision on `floor`."""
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

    final_relics = {canonical_relic_id(r) for r in (run.get("relics") or ()) if r}
    relics = set()
    starter_relic = STARTER_RELICS.get(character)
    run_relics_list = [canonical_relic_id(r) for r in (run.get("relics") or ()) if r]
    if run.get("neow_bonus") == "BOSS_RELIC":
        # Neow boss-relic swap removes the starter relic and puts the swapped boss relic at index 0.
        if neow.get("relicsObtained"):
            relics.update(canonical_relic_id(r) for r in neow["relicsObtained"] if r)
        elif run_relics_list:
            relics.add(run_relics_list[0])
    else:
        if starter_relic:
            relics.add(starter_relic)
        relics.update(canonical_relic_id(r) for r in (neow.get("relicsObtained") or ()) if r)
        if not neow.get("relicsObtained"):
            if run.get("neow_bonus") == "THREE_ENEMY_KILL":
                relics.add("NeowsBlessing")
            elif run.get("neow_bonus") == "RANDOM_COMMON_RELIC" and len(run_relics_list) >= 2:
                relics.add(run_relics_list[1])

    for event in run.get("event_choices") or ():
        if int(event.get("floor", 999)) >= floor:
            continue
        for card in event.get("cards_obtained") or ():
            deck[base_card_id(card)] += 1
        for card in (*((event.get("cards_removed") or ())), *((event.get("cards_transformed") or ()))):
            cid = base_card_id(card)
            if deck[cid] > 0:
                deck[cid] -= 1
        for rid in event.get("relics_obtained") or ():
            if rid:
                relics.add(canonical_relic_id(rid))
        for rid in event.get("relics_lost") or ():
            if rid:
                relics.discard(canonical_relic_id(rid))

    for r in (run.get("relics_obtained") or ()):
        if isinstance(r, dict) and r.get("key") and int(r.get("floor", 999)) < floor:
            relics.add(canonical_relic_id(r["key"]))
    for f, r in zip((17, 34), run.get("boss_relics") or ()):
        if isinstance(r, dict) and f < floor and r.get("picked"):
            picked_r = canonical_relic_id(r["picked"])
            relics.add(picked_r)
            replaced = STARTER_RELIC_UPGRADES.get(picked_r)
            if replaced:
                relics.discard(replaced)
    for item, p_floor in zip(run.get("items_purchased") or (), run.get("item_purchase_floors") or ()):
        if not item or int(p_floor) >= floor:
            continue
        canon_r = canonical_relic_id(item)
        if canon_r in final_relics or canon_r in RELIC_SHOP_VALUE or canon_r in ENERGY_RELICS:
            relics.add(canon_r)
        elif item in POTION_SHOP_VALUE or "Potion" in item or item.endswith(("Brew", "Juice", "Oil", "Jar", "Elixir")):
            continue
        else:
            deck[base_card_id(item)] += 1

    deck = Counter({k: v for k, v in deck.items() if v > 0})

    act_boss = None
    boss_floor = 16 if floor <= 16 else 33 if floor <= 33 else 50
    for fight in run.get("damage_taken") or ():
        if int(fight.get("floor", -1)) == boss_floor:
            act_boss = canonical_boss_id(fight.get("enemies"))
            break
    return {"deck": deck, "relics": relics, "act_boss": act_boss}


def samples(run):
    character = run["character_chosen"]
    rooms = run.get("path_per_floor") or []
    for choice in run.get("card_choices") or ():
        if "floor" not in choice or "picked" not in choice or "not_picked" not in choice:
            continue
        floor = int(choice["floor"])
        if not 0 < floor <= len(rooms) or rooms[floor - 1] not in {"B", "M", "E"}:
            continue
        chosen = reward_token(choice["picked"])
        tokens = sorted({chosen, "skip", *(reward_token(c) for c in choice["not_picked"])})
        if len(tokens) > 1:
            ctx = reconstruct_state_at_floor(run, floor)
            yield "cards", chosen, {t: choice_features("cards", t, character, floor, deck_context=ctx) for t in tokens}

    ruby = False
    hp_curve = run.get("current_hp_per_floor") or []
    max_hp_curve = run.get("max_hp_per_floor") or []
    for choice in sorted(run.get("campfire_choices") or (), key=lambda c: c.get("floor", 0)):
        if "floor" not in choice or "key" not in choice:
            continue
        floor = int(choice["floor"])
        chosen = choice["key"].lower()
        tokens = {"smith", "rest"} if ruby else {"smith", "rest", "recall"}
        ruby |= chosen == "recall"
        if not 2 <= floor <= min(len(hp_curve), len(max_hp_curve)) or chosen not in tokens:
            continue
        ctx = reconstruct_state_at_floor(run, floor)
        if ctx["relics"] & {"Coffee Dripper", "Fusion Hammer", "Eternal Feather", "Shovel", "Peace Pipe", "Girya",
                            "Mark of the Bloom"}:
            continue
        hp = hp_curve[floor - 2] / max(1, max_hp_curve[floor - 2])
        yield "camp", chosen, {t: choice_features("camp", t, character, floor, hp, deck_context=ctx) for t in sorted(tokens)}

    for floor, boss_offer in zip((17, 34), run.get("boss_relics") or ()):
        if not isinstance(boss_offer, dict):
            continue
        picked = boss_offer.get("picked")
        not_picked = boss_offer.get("not_picked") or []
        if not picked or picked in {"SKIP", "skip"}:
            continue
        chosen = f"relic:{canonical_relic_id(picked)}"
        tokens = sorted({chosen, *(f"relic:{canonical_relic_id(r)}" for r in not_picked if r)})
        if len(tokens) > 1:
            ctx = reconstruct_state_at_floor(run, floor)
            yield "boss_relics", chosen, {t: choice_features("boss_relics", t, character, floor, deck_context=ctx) for t in tokens}


def fit(rows, epochs=30):
    weights = defaultdict(float)
    rng = random.Random(20)
    normalized = []
    for row in rows:
        if len(row) == 3:
            normalized.append(row)
        else:
            normalized.append((row[0], row[1], 1.0))
    for epoch in range(epochs):
        rng.shuffle(normalized)
        rate = .08 / math.sqrt(epoch + 1)
        for chosen, options, sample_weight in normalized:
            scores = {t: linear_score(weights, features) for t, features in options.items()}
            top = max(scores.values())
            masses = {t: math.exp(s - top) for t, s in scores.items()}
            total = sum(masses.values())
            step = rate * sample_weight
            for token, features in options.items():
                error = (token == chosen) - masses[token] / total
                for feature, value in features.items():
                    weights[feature] += step * error * value
        for feature in weights:
            weights[feature] *= .995
    return {key: round(value, 6) for key, value in sorted(weights.items())}


def winning_episodes(runs, *, sample_weight=1.0, **filter_kwargs):
    episodes = {}
    for run in runs:
        if filter_reason(run, **filter_kwargs) is None:
            identity = str(run["seed_played"]), run["character_chosen"]
            if identity not in episodes:
                episodes[identity] = [(*row, sample_weight) for row in samples(run)]
    return episodes


def export_filtered_runs(runs, out_path, *, max_runs=None, **filter_kwargs):
    """Stream raw run records, deduplicate qualifying A20H victories, and write compact JSONL(.gz)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    kept_chars = Counter()
    rejected = Counter()
    scanned = 0
    duplicates = 0
    is_gz = out_path.name.lower().endswith(".gz")
    opener = (lambda p: gzip.open(p, "wt", encoding="utf-8")) if is_gz else (lambda p: p.open("w", encoding="utf-8"))
    with opener(out_path) as handle:
        for run in runs:
            scanned += 1
            reason = filter_reason(run, **filter_kwargs)
            if reason is not None:
                rejected[reason] += 1
                continue
            identity = str(run["seed_played"]), run["character_chosen"]
            if identity in seen:
                duplicates += 1
                continue
            seen.add(identity)
            kept_chars[run["character_chosen"]] += 1
            handle.write(json.dumps(run, ensure_ascii=False, separators=(",", ":")) + "\n")
            if max_runs is not None and len(seen) >= max_runs:
                break
    return {
        "scanned": scanned,
        "kept": len(seen),
        "duplicates": duplicates,
        "characters": dict(sorted(kept_chars.items())),
        "rejected": dict(sorted(rejected.items())),
        "out": str(out_path),
    }


def held_out_seeds(seeds):
    ordered = sorted(seeds, key=lambda seed: hashlib.sha256(seed.encode()).digest())
    return set(ordered[:len(ordered) // 5])


def held_out_identities_stratified(identities):
    """Stratified 20% held-out split per character so each class gets balanced evaluation."""
    by_char = defaultdict(list)
    for seed, character in identities:
        by_char[character].append((seed, character))
    held = set()
    for character, items in by_char.items():
        ordered = sorted(items, key=lambda item: hashlib.sha256(f"{item[1]}:{item[0]}".encode()).digest())
        k = max(1, len(ordered) // 5) if len(ordered) >= 5 else 0
        held.update(ordered[:k])
    if not held and len(identities) >= 5:
        ordered_all = sorted(identities, key=lambda item: hashlib.sha256(f"{item[1]}:{item[0]}".encode()).digest())
        held.update(ordered_all[:max(1, len(ordered_all) // 5)])
    return held


def train(runs, extra_runs=(), reference=None, *, priority_runs=(), priority_weight=3.0, **filter_kwargs):
    episodes = winning_episodes(runs, sample_weight=1.0, **filter_kwargs)
    original_ids = set(episodes)
    if len(original_ids) < 5:
        raise ValueError("Need at least five separate A20 Heart-winning seeds.")
    held = held_out_identities_stratified(original_ids)
    for identity, rows in winning_episodes(extra_runs, sample_weight=1.0, **filter_kwargs).items():
        episodes.setdefault(identity, rows)
    for identity, rows in winning_episodes(priority_runs, sample_weight=priority_weight, **filter_kwargs).items():
        # Priority curated runs override generic duplicates so modern NoSL runs take precedence.
        episodes[identity] = rows
    extra_ids = set(episodes) - original_ids
    if extra_ids:
        held.update(held_out_identities_stratified(extra_ids))
    model = {
        "version": 3,
        "source": "public A20 Heart run history",
        "sl_status": "not documented per run unless curated priority source",
        "target": "ascension 20, final recorded enemy The Heart, victory",
        "episodes": len(episodes),
        "held_out_seeds": len(held),
        "test_seed_ids": sorted(f"{c}:{s}" for s, c in held),
        "characters": dict(Counter(c for _, c in episodes)),
        "by_character": {c: {} for c in sorted({c for _, c in episodes})},
        "evaluation": {},
    }
    for task in ("camp", "cards", "boss_relics"):
        training, test = [], []
        train_by_char = defaultdict(list)
        test_by_char = defaultdict(list)
        for identity, rows in episodes.items():
            _, character = identity
            task_rows = [(t, opts, w) for name, t, opts, w in rows if name == task]
            if identity in held:
                test.extend(task_rows)
                test_by_char[character].extend(task_rows)
            else:
                training.extend(task_rows)
                train_by_char[character].extend(task_rows)
        if not test or not training:
            if task == "boss_relics":
                continue
            raise ValueError(f"No train/test examples for {task}")
        # Global fallback weights + isolated per-character weights (prevents cross-class feature contamination).
        global_weights = fit(training)
        model[task] = global_weights

        total_hits = 0
        total_baseline = 0
        total_ref = 0
        by_char = {}
        min_isolated = 200 if task == "cards" else 500
        for character in sorted(set(train_by_char) | set(test_by_char)):
            char_train = train_by_char[character]
            char_test = test_by_char[character]
            char_weights = fit(char_train) if len(char_train) >= min_isolated else global_weights
            model["by_character"].setdefault(character, {})[task] = char_weights
            c_hits = sum(max(opts, key=lambda t: linear_score(char_weights, opts[t])) == chosen for chosen, opts, _ in char_test)
            picked = Counter(chosen for chosen, _, _ in char_train)
            offered = Counter(t for _, opts, _ in char_train for t in opts)
            c_base = sum(max(opts, key=lambda t: (picked[t] + 1) / (offered[t] + 2)) == chosen for chosen, opts, _ in char_test)
            total_hits += c_hits
            total_baseline += c_base
            char_entry = {
                "train": len(char_train),
                "test": len(char_test),
                "correct": c_hits,
                "pick_rate_correct": c_base,
            }
            if reference is not None:
                ref_w = task_weights_for(reference, task, character)
                if ref_w:
                    c_ref = sum(max(opts, key=lambda t: linear_score(ref_w, opts[t])) == chosen for chosen, opts, _ in char_test)
                    char_entry["reference_correct"] = c_ref
                    total_ref += c_ref
            by_char[character] = char_entry
        model["evaluation"][task] = {
            "train": len(training), "test": len(test), "correct": total_hits,
            "pick_rate_correct": total_baseline, "by_character": by_char,
        }
        if reference is not None and task in reference:
            model["evaluation"][task]["reference_correct"] = total_ref
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, action="append", required=True,
                        help="Run-history file, directory, ZIP, .gz, or .tar.gz (supports Mega Crit telemetry dumps).")
    parser.add_argument("--extra-history", type=Path, action="append", default=[],
                        help="Additional sources. Keep the original seeds in their existing split.")
    parser.add_argument("--priority-history", type=Path, action="append", default=[],
                        help="Curated high-winrate v2.2 NoSL run history weighted higher during fitting.")
    parser.add_argument("--priority-weight", type=float, default=3.0,
                        help="Training sample weight multiplier for --priority-history runs (default: 3.0).")
    parser.add_argument("--strict-quality", action="store_true",
                        help="Reject seeded runs, non-prod runs, and implausible playtime (<min-playtime).")
    parser.add_argument("--min-playtime", type=int, default=300,
                        help="Minimum run playtime in seconds under --strict-quality (default: 300).")
    parser.add_argument("--min-timestamp", type=int, default=None,
                        help="Only keep runs with Unix timestamp >= this value (e.g., 1593561600 for 2020-07-01+).")
    parser.add_argument("--no-mods", action="store_true",
                        help="Under --strict-quality, reject runs with non-empty mods list.")
    parser.add_argument("--export-filtered", type=Path,
                        help="Stream and save deduplicated qualifying A20H runs to .jsonl or .jsonl.gz and exit.")
    parser.add_argument("--max-runs", type=int, default=None,
                        help="Optional cap on exported runs when using --export-filtered.")
    parser.add_argument("--reference", type=Path, help="Score previous weights on the same held-out decisions.")
    parser.add_argument("--out", type=Path, default=DEFAULT_POLICY_DIR / "heart.json")
    args = parser.parse_args()
    filter_kwargs = {
        "strict_quality": args.strict_quality,
        "min_playtime": args.min_playtime,
        "min_timestamp": args.min_timestamp,
        "no_mods": args.no_mods,
    }
    if args.export_filtered:
        all_sources = chain.from_iterable(map(history_records, (*args.history, *args.extra_history, *args.priority_history)))
        summary = export_filtered_runs(all_sources, args.export_filtered, max_runs=args.max_runs, **filter_kwargs)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
        model = train(
            chain.from_iterable(map(history_records, args.history)),
            chain.from_iterable(map(history_records, args.extra_history)),
            reference,
            priority_runs=chain.from_iterable(map(history_records, args.priority_history)),
            priority_weight=args.priority_weight,
            **filter_kwargs,
        )
        write_model(args.out, model)
        print(model["episodes"], model["characters"], model["evaluation"])
