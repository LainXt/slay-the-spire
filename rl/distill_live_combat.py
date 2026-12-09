"""Phase 3: Distill per-character 4-class `CombatNet` checkpoints from live combat traces.

Reads JSONL traces recorded by `agent.py --record` or `evaluate.py` (or Java solver step exports),
encodes each `(state, action)` pair with the shared 4-character `rl.combat_net.encode_combat_state`,
and trains a per-character `CombatNet` (`policies/rl_combat_{silent|defect|watcher|ironclad}.pt`).
"""

import argparse
import json
import math
from pathlib import Path
import random

from local_policy import DEFAULT_POLICY_DIR
from rl.combat_net import (
    CombatNet, collate_combat_batch, encode_combat_state, expand_live_combat_actions,
)


CHAR_FILE_STEM = {
    "IRONCLAD": "ironclad",
    "THE_SILENT": "silent",
    "DEFECT": "defect",
    "WATCHER": "watcher",
}


def load_live_combat_pairs(trace_paths, character):
    """Extract `(encoded, target_idx)` from live JSONL trace files for `character`."""
    pairs = []
    for raw_path in trace_paths:
        path = Path(raw_path)
        files = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
        for file in files:
            if not file.is_file():
                continue
            with file.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("kind") not in {"choice", "combat_step"}:
                        continue
                    state = row.get("state") or {}
                    if state.get("class") != character:
                        continue
                    if state.get("room_phase") != "COMBAT" or state.get("screen_type", "NONE") != "NONE":
                        continue
                    actions = state.get("actions") or []
                    flat = expand_live_combat_actions(state, actions)
                    if len(flat) < 2:
                        continue
                    chosen = row.get("action") or {}
                    target_idx = next(
                        (
                            i for i, opt in enumerate(flat)
                            if opt.get("action") == chosen.get("action")
                            and opt.get("index") == chosen.get("index")
                            and opt.get("target") == chosen.get("target")
                        ),
                        None,
                    )
                    if target_idx is None:
                        continue
                    pairs.append((encode_combat_state(state, flat), target_idx))
    return pairs


def distill_live_character(character, pairs, *, epochs=15, batch_size=64, lr=1e-3, d_model=128, device="cpu", out_path=None):
    import torch
    import torch.nn.functional as F

    if len(pairs) < 10:
        raise ValueError(f"Need at least 10 live combat transitions for {character} (found {len(pairs)}).")
    rng = random.Random(42)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    split = max(1, len(shuffled) // 5)
    val_rows = shuffled[:split]
    train_rows = shuffled[split:]

    model = CombatNet(d_model=d_model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_acc = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        progress = (ep - 1) / max(1, epochs)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        rng.shuffle(train_rows)
        for start in range(0, len(train_rows), batch_size):
            chunk = train_rows[start:start + batch_size]
            batch = collate_combat_batch([r[0] for r in chunk], device=device)
            targets = torch.tensor([r[1] for r in chunk], dtype=torch.long, device=device)
            logits, _ = model(batch)
            loss = F.cross_entropy(logits, targets)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        hits = 0
        with torch.no_grad():
            for start in range(0, len(val_rows), batch_size):
                chunk = val_rows[start:start + batch_size]
                batch = collate_combat_batch([r[0] for r in chunk], device=device)
                logits, _ = model(batch)
                preds = torch.argmax(logits, dim=-1).cpu().tolist()
                hits += sum(int(p == r[1]) for p, r in zip(preds, chunk))
        acc = hits / max(1, len(val_rows))
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    meta = {
        "character": character,
        "stage": "live_combat_distill",
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "val_acc": round(best_acc, 4),
    }
    if out_path is not None:
        model.save_checkpoint(Path(out_path), meta=meta)
    return model, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", choices=tuple(CHAR_FILE_STEM), required=True)
    parser.add_argument("--traces", type=Path, nargs="+", required=True, help="JSONL trace files or directories.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = load_live_combat_pairs(args.traces, args.character)
    out_path = args.out or (DEFAULT_POLICY_DIR / f"rl_combat_{CHAR_FILE_STEM[args.character]}.pt")
    _, meta = distill_live_character(
        args.character, pairs, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, d_model=args.d_model, device=device, out_path=out_path,
    )
    print(json.dumps({"out": str(out_path), **meta}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
