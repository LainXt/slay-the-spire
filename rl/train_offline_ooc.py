"""Phase 2: Offline supervised (BC / ListNet) trainer for per-character 4-class OutOfCombatNet.

Reconstructs A20 Heart-winning human trajectories (`CARD_REWARD`, `REST`, `BOSS_REWARD`)
using the exact same `rl.encoder.encode_decision()` pipeline used at live inference time,
bypassing the Ironclad-only C++ simulator for Silent, Defect, and Watcher.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

from canonical_ids import (
    CHARACTER_ORDER, canonical_boss_id, canonical_card_base, canonical_relic_id, card_cost_band,
)
from local_policy import DEFAULT_POLICY_DIR, load_policies
from rl.encoder import encode_decision
from rl.model import OutOfCombatNet, collate_batch
from train_heart import filter_reason, reconstruct_state_at_floor
from train_policy import history_records


CHAR_FILE_STEM = {
    "IRONCLAD": "ironclad",
    "THE_SILENT": "silent",
    "DEFECT": "defect",
    "WATCHER": "watcher",
}


def _approx_cost(card_id):
    band = card_cost_band(card_id)
    if band == "zero":
        return 0
    if band == "high":
        return 2
    if band == "x":
        return -1
    return 1


def _build_live_like_state(run, floor, screen_type, screen_state, hp, max_hp, ctx, keys=None):
    character = run["character_chosen"]
    act = 1 if floor <= 17 else 2 if floor <= 34 else 3 if floor <= 51 else 4
    gold_curve = run.get("gold_per_floor") or []
    gold = int(gold_curve[floor - 2]) if 2 <= floor <= len(gold_curve) + 1 and (floor - 2) < len(gold_curve) else 100
    deck_cards = [
        {"id": cid, "copies": cnt, "upgrades": 0, "cost": _approx_cost(cid), "type": "CURSE" if cid == "AscendersBane" else "SKILL"}
        for cid, cnt in sorted(ctx["deck"].items())
    ]
    relics = [{"id": r} for r in sorted(ctx["relics"])]
    area = "deckbuilding" if screen_type == "CARD_REWARD" else "event"
    return {
        "in_game": True,
        "ready_for_command": True,
        "class": character,
        "ascension_level": int(run.get("ascension_level", 20)),
        "act": act,
        "floor": floor,
        "current_hp": int(hp),
        "max_hp": max(1, int(max_hp)),
        "gold": gold,
        "act_boss": canonical_boss_id(ctx.get("act_boss")),
        "keys": keys or {"emerald": False, "ruby": False, "sapphire": False},
        "relics": relics,
        "potions": [],
        "screen_type": screen_type,
        "screen_state": screen_state,
        "decision": {
            "area": area,
            "context": {
                "deck": {"cards": deck_cards},
                "combat_history": [],
            },
        },
    }


def extract_ooc_examples(run, heart_model=None):
    """Extract `(screen_type, encoded, target_idx)` supervised examples from one A20H run."""
    examples = []
    rooms = run.get("path_per_floor") or []
    hp_curve = run.get("current_hp_per_floor") or []
    max_hp_curve = run.get("max_hp_per_floor") or []

    def hp_at(fl):
        if 2 <= fl <= min(len(hp_curve), len(max_hp_curve)):
            return hp_curve[fl - 2], max_hp_curve[fl - 2]
        return (hp_curve[-1] if hp_curve else 60), (max_hp_curve[-1] if max_hp_curve else 75)

    # 1) Card Rewards
    for choice in run.get("card_choices") or ():
        if "floor" not in choice or "picked" not in choice or "not_picked" not in choice:
            continue
        floor = int(choice["floor"])
        if not 0 < floor <= len(rooms) or rooms[floor - 1] not in {"B", "M", "E"}:
            continue
        picked_raw = choice["picked"]
        offered_raw = list(choice.get("not_picked") or ())
        if picked_raw not in {"SKIP", "Singing Bowl", "SingingBowl"}:
            offered_raw.append(picked_raw)
        if not offered_raw:
            continue
        # Deterministic shuffle order by floor + card name so position bias cannot leak the label
        offered_sorted = sorted(offered_raw)
        cards_ss = []
        options = []
        target_idx = None
        for idx, raw_card in enumerate(offered_sorted):
            base = canonical_card_base(raw_card)
            upg = 1 if "+" in str(raw_card) else 0
            cards_ss.append({"id": base, "name": base, "upgrades": upg, "cost": _approx_cost(base), "type": "SKILL"})
            options.append({"action": "choose", "index": idx, "token": f"card:{base}"})
            if target_idx is None and raw_card == picked_raw:
                target_idx = idx
        skip_idx = len(options)
        options.append({"action": "skip", "token": "skip"})
        if picked_raw in {"SKIP", "Singing Bowl", "SingingBowl"}:
            target_idx = skip_idx
        if target_idx is None or len(options) < 2:
            continue
        hp, max_hp = hp_at(floor)
        ctx = reconstruct_state_at_floor(run, floor)
        state = _build_live_like_state(
            run, floor, "CARD_REWARD", {"cards": cards_ss, "skip_available": True}, hp, max_hp, ctx,
        )
        examples.append(("CARD_REWARD", encode_decision(state, options, heart_model=heart_model), target_idx))

    # 2) Campfire (REST / SMITH / RECALL)
    ruby = False
    for choice in sorted(run.get("campfire_choices") or (), key=lambda c: c.get("floor", 0)):
        if "floor" not in choice or "key" not in choice:
            continue
        floor = int(choice["floor"])
        chosen = str(choice["key"]).lower()
        avail = ["rest", "smith"] if ruby else ["rest", "smith", "recall"]
        ruby |= chosen == "recall"
        if chosen not in avail:
            continue
        ctx = reconstruct_state_at_floor(run, floor)
        if ctx["relics"] & {"Coffee Dripper", "Fusion Hammer", "Eternal Feather", "Shovel", "Peace Pipe", "Girya", "Mark of the Bloom"}:
            continue
        hp, max_hp = hp_at(floor)
        options = [{"action": "choose", "index": i, "token": f"choose:{tok}"} for i, tok in enumerate(avail)]
        target_idx = avail.index(chosen)
        state = _build_live_like_state(
            run, floor, "REST", {"rest_options": avail}, hp, max_hp, ctx,
            keys={"emerald": False, "ruby": ruby, "sapphire": False},
        )
        examples.append(("REST", encode_decision(state, options, heart_model=heart_model), target_idx))

    # 3) Boss Relics
    for floor, boss_offer in zip((17, 34), run.get("boss_relics") or ()):
        if not isinstance(boss_offer, dict):
            continue
        picked = boss_offer.get("picked")
        not_picked = [r for r in (boss_offer.get("not_picked") or ()) if r]
        if not picked or picked in {"SKIP", "skip"}:
            continue
        all_relics = sorted({canonical_relic_id(picked), *(canonical_relic_id(r) for r in not_picked)})
        if len(all_relics) < 2:
            continue
        relics_ss = [{"id": r, "name": r} for r in all_relics]
        options = [{"action": "choose", "index": i, "token": f"choose:{r.casefold()}"} for i, r in enumerate(all_relics)]
        target_idx = all_relics.index(canonical_relic_id(picked))
        hp, max_hp = hp_at(floor)
        ctx = reconstruct_state_at_floor(run, floor)
        state = _build_live_like_state(run, floor, "BOSS_REWARD", {"relics": relics_ss}, hp, max_hp, ctx)
        examples.append(("BOSS_REWARD", encode_decision(state, options, heart_model=heart_model), target_idx))

    return examples


def train_character_ooc(
    character,
    runs,
    *,
    heart_model=None,
    epochs=20,
    batch_size=64,
    lr=8e-4,
    weight_decay=3e-4,
    d_model=128,
    device="cpu",
    out_path=None,
):
    import torch
    import torch.nn.functional as F

    # Deduplicate per seed and do deterministic 80/20 seed-level split
    by_seed = {}
    for run in runs:
        if run.get("character_chosen") != character:
            continue
        if filter_reason(run) is not None:
            continue
        seed = str(run["seed_played"])
        if seed not in by_seed:
            by_seed[seed] = run

    seeds = sorted(by_seed, key=lambda s: hashlib.sha256(f"{character}:{s}".encode()).digest())
    if len(seeds) < 5:
        raise ValueError(f"Need at least 5 qualifying A20H runs for {character} (found {len(seeds)}).")
    n_test = max(1, len(seeds) // 5)
    test_seeds = set(seeds[:n_test])

    train_rows = []
    test_rows = []
    for seed, run in by_seed.items():
        rows = extract_ooc_examples(run, heart_model=heart_model)
        if seed in test_seeds:
            test_rows.extend(rows)
        else:
            train_rows.extend(rows)

    model = OutOfCombatNet(d_model=d_model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = random.Random(42)

    def eval_rows(rows):
        model.eval()
        tot = 0
        hits = 0
        by_scr = defaultdict(lambda: [0, 0])
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                chunk = rows[start:start + batch_size]
                batch = collate_batch([r[1] for r in chunk], device=device)
                logits, _ = model(batch)
                preds = torch.argmax(logits, dim=-1).cpu().tolist()
                for (scr, _, tgt), pred in zip(chunk, preds):
                    ok = int(pred == tgt)
                    tot += 1
                    hits += ok
                    by_scr[scr][0] += ok
                    by_scr[scr][1] += 1
        return {
            "total": tot,
            "correct": hits,
            "acc": round(hits / max(1, tot), 4),
            "by_screen": {k: {"correct": v[0], "total": v[1], "acc": round(v[0] / max(1, v[1]), 4)} for k, v in sorted(by_scr.items())},
        }

    best_acc = -1.0
    best_eval = None
    best_state = None
    indices = list(range(len(train_rows)))
    for ep in range(1, epochs + 1):
        model.train()
        progress = (ep - 1) / max(1, epochs)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            mb = indices[start:start + batch_size]
            batch = collate_batch([train_rows[i][1] for i in mb], device=device)
            targets = torch.tensor([train_rows[i][2] for i in mb], dtype=torch.long, device=device)
            logits, _ = model(batch)
            loss = F.cross_entropy(logits, targets, label_smoothing=0.03)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        ev = eval_rows(test_rows)
        if ev["acc"] >= best_acc:
            best_acc = ev["acc"]
            best_eval = ev
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    meta = {
        "character": character,
        "stage": "offline_ooc_bc",
        "runs": len(by_seed),
        "train_examples": len(train_rows),
        "test_examples": len(test_rows),
        "eval": best_eval,
    }
    if out_path is not None:
        model.save_checkpoint(Path(out_path), meta=meta)
    return model, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training-data") / "a20h-clean.jsonl.gz",
                        help="Cleaned A20H JSONL(.gz) or raw run history directory/archive.")
    parser.add_argument("--character", choices=("all", "non_ironclad", "THE_SILENT", "DEFECT", "WATCHER", "IRONCLAD"),
                        default="non_ironclad")
    parser.add_argument("--heart", type=Path, default=DEFAULT_POLICY_DIR / "heart-expanded.json")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_POLICY_DIR)
    args = parser.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_policies(DEFAULT_POLICY_DIR, args.heart if args.heart.is_file() else None)
    heart_model = models.get("a20_heart")
    runs = list(history_records(args.data))

    if args.character == "all":
        chars = list(CHARACTER_ORDER)
    elif args.character == "non_ironclad":
        chars = ["THE_SILENT", "DEFECT", "WATCHER"]
    else:
        chars = [args.character]

    report = {}
    for ch in chars:
        t0 = perf_counter()
        out_path = args.out_dir / f"rl_ooc_{CHAR_FILE_STEM[ch]}.pt"
        _, meta = train_character_ooc(
            ch, runs, heart_model=heart_model, epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, d_model=args.d_model, device=device, out_path=out_path,
        )
        meta["seconds"] = round(perf_counter() - t0, 1)
        meta["out"] = str(out_path)
        report[ch] = meta
        print(f"{ch}: runs={meta['runs']} eval={json.dumps(meta['eval'])} -> {out_path} ({meta['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
