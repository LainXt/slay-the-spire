"""AlphaZero-style Advantage-Weighted Self-Play Expert Iteration trainer for OutOfCombatNet.

Collects full A20 runs against the C++ AlphaZero Neural PUCT combat engine (`combat_puct_nn.bin`),
weights every out-of-combat decision by its whole-run Heart outcome (AWR / Rejection Sampling),
and trains a 48-dim `OutOfCombatNet` (`policies/rl_ironclad_a20.pt`) on CUDA (RTX 4060).
"""

import argparse
import multiprocessing as mp
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rl.encoder import GLOBAL_DIM, encode_decision
from rl.model import OutOfCombatNet, collate_batch
from rl.policy import RL_SCREENS, _is_eligible_option, apply_policy_guardrails


def _worker_init():
    if os.name == "nt" and os.path.isdir(r"C:\msys64\ucrt64\bin"):
        os.add_dll_directory(r"C:\msys64\ucrt64\bin")


def _collect_ooc_run(args):
    seed, mcts_sims, explore_eps = args
    import slaythespire as sts
    from local_policy import DEFAULT_POLICY_DIR, load_policies, choose_action, fallback_action, candidates
    from rl.lightspeed_env import LightspeedIroncladEnv

    rng = random.Random(seed ^ 0x5A17)
    models = load_policies(DEFAULT_POLICY_DIR, DEFAULT_POLICY_DIR / "heart-expanded.json")
    heart_model = models.get("a20_heart")
    env = LightspeedIroncladEnv(seed=seed, ascension=20, mcts_sims=mcts_sims)
    state, _ = env.reset(seed=seed)

    rows = []
    done = False
    while not done:
        opts = candidates(state)
        if not opts:
            break
        screen = state.get("screen_type")
        sel = choose_action(state, models)
        chosen = sel[0] if sel else (fallback_action(state) or opts[0])

        # Record strategic decisions matching RLPolicy.choose() action space exactly.
        if screen in RL_SCREENS:
            eligible = [o for o in opts if _is_eligible_option(state, o)]
            if len(eligible) >= 2:
                forced, filtered = apply_policy_guardrails(state, eligible)
                if forced is None and len(filtered) >= 2:
                    # Slight exploration on non-critical screens to diversify trajectories
                    if explore_eps > 0 and rng.random() < explore_eps:
                        chosen_exec = rng.choice(filtered)
                    else:
                        chosen_exec = chosen
                    # Find index of chosen_exec inside filtered
                    match_idx = None
                    for i, opt in enumerate(filtered):
                        if (opt.get("action") == chosen_exec.get("action")
                                and opt.get("index") == chosen_exec.get("index")
                                and opt.get("token") == chosen_exec.get("token")):
                            match_idx = i
                            break
                    if match_idx is not None:
                        enc = encode_decision(state, filtered, heart_model=heart_model)
                        rows.append((enc, match_idx))
                    chosen = chosen_exec

        state, _, done, _ = env.step(chosen)

    fl = int(env.gc.floor_num)
    heart_win = bool(env.gc.outcome == sts.GameOutcome.PLAYER_VICTORY and fl >= 55)
    return heart_win, fl, rows


def train_ooc_awr(samples, device, epochs=22, lr=1.5e-3, resume_path=None):
    if resume_path and os.path.isfile(resume_path):
        try:
            model, meta = OutOfCombatNet.load_checkpoint(resume_path, device=device)
            if model.global_dim != GLOBAL_DIM:
                print(f"Checkpoint global_dim={model.global_dim} != {GLOBAL_DIM}; training fresh 48-dim OutOfCombatNet.")
                model = OutOfCombatNet(global_dim=GLOBAL_DIM).to(device)
        except Exception:
            model = OutOfCombatNet(global_dim=GLOBAL_DIM).to(device)
    else:
        model = OutOfCombatNet(global_dim=GLOBAL_DIM).to(device)

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(samples))
    split = int(len(samples) * 0.92)
    tr_idx, va_idx = perm[:split], perm[split:]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_va = 1e9
    best_sd = None
    bs = 128

    for ep in range(epochs):
        model.train()
        order = rng.permutation(tr_idx)
        for i in range(0, len(order), bs):
            batch_rows = [samples[j] for j in order[i:i + bs]]
            b = collate_batch([r[0] for r in batch_rows], device=device)
            targets = torch.tensor([r[1] for r in batch_rows], dtype=torch.long, device=device)
            weights = torch.tensor([r[2] for r in batch_rows], dtype=torch.float32, device=device)
            v_targets = torch.tensor([r[3] for r in batch_rows], dtype=torch.float32, device=device)
            logits, vals = model(b)
            ce = F.cross_entropy(logits, targets, reduction="none")
            v_loss = (vals - v_targets) ** 2
            loss = (weights * (ce + 0.35 * v_loss)).sum() / weights.sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        va_loss_sum = 0.0
        va_acc = 0
        with torch.no_grad():
            for i in range(0, len(va_idx), bs):
                batch_rows = [samples[j] for j in va_idx[i:i + bs]]
                b = collate_batch([r[0] for r in batch_rows], device=device)
                targets = torch.tensor([r[1] for r in batch_rows], dtype=torch.long, device=device)
                logits, _ = model(b)
                va_loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
                va_acc += int((logits.argmax(dim=-1) == targets).sum().item())
        va_loss = va_loss_sum / max(1, len(va_idx))
        va_acc_pct = 100.0 * va_acc / max(1, len(va_idx))
        if va_loss < best_va:
            best_va = va_loss
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) in {1, 5, 10, 15, epochs}:
            print(f"  Epoch {ep+1:2d}/{epochs} | val CE={va_loss:.4f} acc={va_acc_pct:.1f}%", flush=True)

    if best_sd is not None:
        model.load_state_dict(best_sd)
    return model, best_va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=400)
    ap.add_argument("--seed-start", type=int, default=300000)
    ap.add_argument("--mcts-sims", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--explore-eps", type=float, default=0.04)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--out", type=str, default="policies/rl_ironclad_a20.pt")
    args = ap.parse_args()

    t0 = time.time()
    ctx = mp.get_context("spawn")
    tasks = [(args.seed_start + i, args.mcts_sims, args.explore_eps) for i in range(args.runs)]
    samples = []
    wins = 0
    floors = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_worker_init) as ex:
        for heart_win, fl, rows in ex.map(_collect_ooc_run, tasks):
            wins += int(heart_win)
            floors.append(fl)
            # Advantage-Weighted Self-Play: heavily upweight Heart victories, downweight early deaths!
            if heart_win:
                w, vt = 2.0, 1.0
            elif fl >= 52:
                w, vt = 0.5, 0.35
            elif fl >= 35:
                w, vt = 0.15, -0.3
            else:
                w, vt = 0.05, -0.8
            for enc, act_idx in rows:
                samples.append((enc, act_idx, w, vt))

    dt = time.time() - t0
    print(
        f"Collected {args.runs} runs in {dt:.1f}s | Heart={wins}/{args.runs} ({100*wins/args.runs:.1f}%) "
        f"| MeanFloor={np.mean(floors):.2f} | decisions={len(samples)}",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training 48-dim OutOfCombatNet (AWR Self-Play) on {device}...", flush=True)
    model, best_va = train_ooc_awr(samples, device=device, epochs=args.epochs, resume_path=args.out)
    meta = {
        "character": "IRONCLAD",
        "method": "alphazero_awr_selfplay",
        "runs": args.runs,
        "selfplay_heart_rate": wins / max(1, args.runs),
        "val_ce": best_va,
    }
    model.save_checkpoint(args.out, meta=meta)
    print(f"Saved upgraded 48-dim OutOfCombatNet to {args.out} (val CE={best_va:.4f})", flush=True)


if __name__ == "__main__":
    main()
