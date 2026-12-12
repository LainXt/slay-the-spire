"""Iterative AlphaZero trainer for RTX 4060 Card-Attention `GpuCombatNet` (`policies/gpu_combat_net.pt`).

Uses 16 parallel C++ MCTS worker threads (with GIL released inside C++) served by 1 shared
RTX 4060 FP16 CUDA-Graph GPU server thread (`GpuMctsServer`), collecting full packed combat
states (exact hand + draw + discard + exhaust + monsters + actions) and training the 1M-param
Card-Attention Residual Network with mixed-precision AMP on RTX 4060!
"""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if os.name == "nt" and os.path.isdir(r"C:\msys64\ucrt64\bin"):
    os.add_dll_directory(r"C:\msys64\ucrt64\bin")

import numpy as np
import torch
import torch.nn.functional as F

import slaythespire as sts
from local_policy import DEFAULT_POLICY_DIR, candidates, choose_action, fallback_action, load_policies
from rl.gpu_combat_net import (
    A_DIM, FLOAT_ROW_DIM, G_DIM, HAND_META_DIM, INT_ROW_DIM, MAX_ACTIONS,
    MAX_DISCARD, MAX_DRAW, MAX_EXHAUST, MAX_HAND, MAX_MONSTERS, MON_DIM,
    GpuCombatNet,
)
from rl.gpu_mcts_server import GpuMctsServer
from rl.lightspeed_env import LightspeedIroncladEnv


def _collect_run_threaded(args):
    seed, mcts_sims, max_nodes, models = args
    env = LightspeedIroncladEnv(seed=seed, ascension=20, mcts_sims=mcts_sims)
    ints_list = []
    floats_list = []
    pi_list = []
    zf_list = []

    def _traced_combat():
        hp_before = int(env.gc.cur_hp)
        floor = int(env.gc.floor_num)
        act = int(env.gc.act)
        room = str(env.gc.cur_room).split(".")[-1]
        data = env.agent.play_battle_gpu_data(env.gc, max_nodes)
        hp_after = int(env.gc.cur_hp)
        env.combat_history.append({
            "act": act,
            "floor": floor,
            "room_type": "MonsterRoomElite" if room == "ELITE" else "MonsterRoomBoss" if room == "BOSS" else "MonsterRoom",
            "hp_loss": max(0, hp_before - hp_after),
        })
        n = int(data["ints"].shape[0])
        if n > 0:
            ints_list.append(data["ints"])
            floats_list.append(data["floats"])
            pi_list.append(data["pi"])
            zf_list.append(np.full((n,), float(data["z_fight"]), dtype=np.float32))

    env._run_cpp_combat = _traced_combat
    state, _ = env.reset(seed=seed)
    done = False
    while not done:
        opts = candidates(state)
        if not opts:
            break
        sel = choose_action(state, models)
        ch = sel[0] if sel else (fallback_action(state) or opts[0])
        state, _, done, _ = env.step(ch)

    fl = int(env.gc.floor_num)
    heart_win = 1.0 if (env.gc.outcome == sts.GameOutcome.PLAYER_VICTORY and fl >= 55) else 0.0
    if ints_list:
        ints_all = np.concatenate(ints_list, axis=0)
        floats_all = np.concatenate(floats_list, axis=0)
        pi_all = np.concatenate(pi_list, axis=0)
        zf_all = np.concatenate(zf_list, axis=0)
        zr_all = np.full((ints_all.shape[0],), heart_win, dtype=np.float32)
    else:
        ints_all = np.zeros((0, INT_ROW_DIM), dtype=np.int32)
        floats_all = np.zeros((0, FLOAT_ROW_DIM), dtype=np.float32)
        pi_all = np.zeros((0, MAX_ACTIONS), dtype=np.float32)
        zf_all = np.zeros((0,), dtype=np.float32)
        zr_all = np.zeros((0,), dtype=np.float32)
    return heart_win, fl, ints_all, floats_all, pi_all, zf_all, zr_all


def _forward_packed_train(model, t_ints, t_floats):
    i = t_ints.long()
    f = t_floats
    g = f[:, 0:64]
    h_meta = f[:, 64:104].view(-1, MAX_HAND, HAND_META_DIM)
    m_f = f[:, 104:174].view(-1, MAX_MONSTERS, MON_DIM)
    a_f = f[:, 174:942].view(-1, MAX_ACTIONS, A_DIM)
    h_ids = i[:, 0:10]
    d_ids = i[:, 10:34]
    c_ids = i[:, 34:58]
    e_ids = i[:, 58:74]
    m_ids = i[:, 74:79]
    a_cids = i[:, 79:103]
    a_cnt = i[:, 103].clamp(1, MAX_ACTIONS)
    return model(g, h_ids, h_meta, d_ids, c_ids, e_ids, m_ids, m_f, a_cids, a_f, a_cnt)


def train_gpu_net(ints_np, floats_np, pi_np, zf_np, zr_np, device, val_start=None, resume_path=None, epochs=24, lr=1.0e-3, batch_size=512):
    if resume_path and os.path.isfile(resume_path):
        model, _ = GpuCombatNet.load_checkpoint(resume_path, device=device)
        model.float()
    else:
        model = GpuCombatNet().to(device)

    N = int(ints_np.shape[0])
    rng = np.random.default_rng(2026)
    if val_start is not None and 0 < val_start < N:
        tr_idx = np.arange(0, val_start, dtype=np.int64)
        va_idx = np.arange(val_start, N, dtype=np.int64)
    else:
        perm = rng.permutation(N)
        split = int(N * 0.92)
        tr_idx, va_idx = perm[:split], perm[split:]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_va = 1e9
    best_sd = None
    best_metrics = {}

    for ep in range(epochs):
        model.train()
        order = rng.permutation(tr_idx)
        for off in range(0, len(order), batch_size):
            idx = order[off:off + batch_size]
            ti = torch.from_numpy(ints_np[idx]).to(device, non_blocking=True)
            tf = torch.from_numpy(floats_np[idx]).to(device, non_blocking=True)
            tp = torch.from_numpy(pi_np[idx]).to(device, non_blocking=True)
            tzf = torch.from_numpy(zf_np[idx]).to(device, non_blocking=True)
            tzr = torch.from_numpy(zr_np[idx]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits, vf_logit, vr_logit = _forward_packed_train(model, ti, tf)
                log_p = F.log_softmax(logits.float(), dim=-1)
                pol_loss = -(tp * log_p).sum(dim=-1).mean()
                vf_loss = F.mse_loss(torch.sigmoid(vf_logit.float()), tzf)
                tzr_smooth = tzr * 0.90 + 0.05
                vr_loss = F.binary_cross_entropy_with_logits(vr_logit.float(), tzr_smooth)
                loss = pol_loss + 0.8 * vf_loss + 0.15 * vr_loss

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        va_pol, va_vf, va_vr, va_top1, va_racc, va_cnt = 0.0, 0.0, 0.0, 0, 0, 0
        with torch.no_grad():
            for off in range(0, len(va_idx), batch_size):
                idx = va_idx[off:off + batch_size]
                ti = torch.from_numpy(ints_np[idx]).to(device, non_blocking=True)
                tf = torch.from_numpy(floats_np[idx]).to(device, non_blocking=True)
                tp = torch.from_numpy(pi_np[idx]).to(device, non_blocking=True)
                tzf = torch.from_numpy(zf_np[idx]).to(device, non_blocking=True)
                tzr = torch.from_numpy(zr_np[idx]).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits, vf_logit, vr_logit = _forward_packed_train(model, ti, tf)
                log_p = F.log_softmax(logits.float(), dim=-1)
                bs_n = len(idx)
                va_pol += (-(tp * log_p).sum(dim=-1).sum()).item()
                va_vf += F.mse_loss(torch.sigmoid(vf_logit.float()), tzf, reduction="sum").item()
                va_vr += F.binary_cross_entropy_with_logits(vr_logit.float(), tzr, reduction="sum").item()
                va_top1 += int((logits.argmax(dim=-1) == tp.argmax(dim=-1)).sum().item())
                va_racc += int(((torch.sigmoid(vr_logit.float()) >= 0.5).float() == tzr).sum().item())
                va_cnt += bs_n

        va_pol /= max(1, va_cnt)
        va_vf /= max(1, va_cnt)
        va_vr /= max(1, va_cnt)
        va_top1_pct = 100.0 * va_top1 / max(1, va_cnt)
        va_racc_pct = 100.0 * va_racc / max(1, va_cnt)
        tot = va_pol + 0.8 * va_vf
        if tot < best_va:
            best_va = tot
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "val_pol": round(va_pol, 4),
                "val_vf_mse": round(va_vf, 4),
                "val_vr_bce": round(va_vr, 4),
                "val_top1_pct": round(va_top1_pct, 2),
                "val_run_acc_pct": round(va_racc_pct, 2),
            }
        if (ep + 1) in {1, 5, 10, 14, epochs}:
            print(
                f"  Epoch {ep+1:2d}/{epochs} | val pol={va_pol:.4f} top1={va_top1_pct:.1f}% "
                f"| vf_mse={va_vf:.4f} | run_bce={va_vr:.4f} run_acc={va_racc_pct:.1f}%",
                flush=True,
            )

    if best_sd is not None:
        model.load_state_dict(best_sd)
    return model, best_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=600)
    ap.add_argument("--seed-start", type=int, default=700000)
    ap.add_argument("--mcts-sims", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-nodes-per-fight", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--init-gpu-ckpt", type=str, default="", help="Optional existing GpuCombatNet checkpoint to drive Batched GPU MCTS self-play")
    ap.add_argument("--resume", action="store_true", help="Warm-start weights from --init-gpu-ckpt")
    ap.add_argument("--save-npz", type=str, default="", help="Optional path to save collected dataset for replay buffer")
    ap.add_argument("--replay-npz", type=str, default="", help="Optional previous .npz dataset to mix into training split")
    ap.add_argument("--train-only-npz", type=str, default="", help="Skip collection and train directly on an existing .npz dataset")
    ap.add_argument("--out", type=str, default="policies/gpu_combat_net.pt")
    args = ap.parse_args()

    if args.train_only_npz and os.path.isfile(args.train_only_npz):
        d = np.load(args.train_only_npz)
        ints_np, floats_np, pi_np, zf_np, zr_np = d["ints"], d["floats"], d["pi"], d["zf"], d["zr"]
        val_start = int(len(ints_np) * 0.92)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Train-only on {args.train_only_npz} ({len(ints_np):,} nodes, val={len(ints_np)-val_start:,}) on {device}...", flush=True)
        model, metrics = train_gpu_net(
            ints_np, floats_np, pi_np, zf_np, zr_np,
            device=device,
            val_start=val_start,
            resume_path=(args.init_gpu_ckpt if args.resume else None),
            epochs=args.epochs,
        )
        model.save_checkpoint(args.out, meta={"character": "IRONCLAD", "nodes": int(len(ints_np)), **metrics})
        print(f"Saved GpuCombatNet to {args.out} | metrics={metrics}", flush=True)
        return

    models = load_policies(DEFAULT_POLICY_DIR, DEFAULT_POLICY_DIR / "heart-expanded.json")
    t0 = time.time()

    puct_bin = DEFAULT_POLICY_DIR / "combat_puct_nn.bin"
    if puct_bin.is_file():
        ok = sts.load_combat_nn_bytes(puct_bin.read_bytes())
        print(f"Loaded Tier-2 CPU PUCT {puct_bin} (ok={ok})", flush=True)

    srv = None
    if args.init_gpu_ckpt and os.path.isfile(args.init_gpu_ckpt):
        print(f"Starting RTX 4060 Two-Tier Batched GPU MCTS Server from {args.init_gpu_ckpt}...", flush=True)
        srv = GpuMctsServer(args.init_gpu_ckpt, max_batch=256, target_batch=128, wait_ms=0.35).start()

    try:
        tasks = [(args.seed_start + i, args.mcts_sims, args.max_nodes_per_fight, models) for i in range(args.runs)]
        ints_all, floats_all, pi_all, zf_all, zr_all = [], [], [], [], []
        wins = 0
        floors = []
        done_runs = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for hw, fl, ia, fa, pa, zfa, zra in ex.map(_collect_run_threaded, tasks):
                done_runs += 1
                wins += int(hw > 0.5)
                floors.append(fl)
                if ia.shape[0] > 0:
                    ints_all.append(ia)
                    floats_all.append(fa)
                    pi_all.append(pa)
                    zf_all.append(zfa)
                    zr_all.append(zra)
                if done_runs % 160 == 0 or done_runs == args.runs:
                    print(
                        f"  [{done_runs}/{args.runs}] Heart={wins}/{done_runs} ({100*wins/done_runs:.1f}%) "
                        f"MeanFloor={np.mean(floors):.1f} elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
    finally:
        if srv is not None:
            print("GPU Server Stats:", srv.stats(), flush=True)
            srv.stop()

    dt = time.time() - t0
    # Run-level leak-free 92/8 split on newly collected runs
    n_runs_valid = len(ints_all)
    split_r = max(1, int(n_runs_valid * 0.92))
    tr_ints = np.concatenate(ints_all[:split_r], axis=0)
    tr_floats = np.concatenate(floats_all[:split_r], axis=0)
    tr_pi = np.concatenate(pi_all[:split_r], axis=0)
    tr_zf = np.concatenate(zf_all[:split_r], axis=0)
    tr_zr = np.concatenate(zr_all[:split_r], axis=0)
    va_ints = np.concatenate(ints_all[split_r:], axis=0)
    va_floats = np.concatenate(floats_all[split_r:], axis=0)
    va_pi = np.concatenate(pi_all[split_r:], axis=0)
    va_zf = np.concatenate(zf_all[split_r:], axis=0)
    va_zr = np.concatenate(zr_all[split_r:], axis=0)

    if args.save_npz:
        Path(args.save_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.save_npz,
            ints=np.concatenate([tr_ints, va_ints], axis=0),
            floats=np.concatenate([tr_floats, va_floats], axis=0),
            pi=np.concatenate([tr_pi, va_pi], axis=0),
            zf=np.concatenate([tr_zf, va_zf], axis=0),
            zr=np.concatenate([tr_zr, va_zr], axis=0),
        )
        print(f"Saved replay buffer to {args.save_npz} ({len(tr_ints)+len(va_ints):,} nodes)", flush=True)

    if args.replay_npz and os.path.isfile(args.replay_npz):
        old = np.load(args.replay_npz)
        tr_ints = np.concatenate([old["ints"], tr_ints], axis=0)
        tr_floats = np.concatenate([old["floats"], tr_floats], axis=0)
        tr_pi = np.concatenate([old["pi"], tr_pi], axis=0)
        tr_zf = np.concatenate([old["zf"], tr_zf], axis=0)
        tr_zr = np.concatenate([old["zr"], tr_zr], axis=0)
        print(f"Mixed replay buffer {args.replay_npz}: total train nodes={len(tr_ints):,}, val nodes={len(va_ints):,}", flush=True)

    val_start = len(tr_ints)
    ints_np = np.concatenate([tr_ints, va_ints], axis=0)
    floats_np = np.concatenate([tr_floats, va_floats], axis=0)
    pi_np = np.concatenate([tr_pi, va_pi], axis=0)
    zf_np = np.concatenate([tr_zf, va_zf], axis=0)
    zr_np = np.concatenate([tr_zr, va_zr], axis=0)

    print(
        f"Collected {args.runs} A20 runs in {dt:.1f}s | Heart={wins}/{args.runs} ({100*wins/args.runs:.1f}%) "
        f"| MeanFloor={np.mean(floors):.2f} | total_nodes={len(ints_np):,} (val={len(va_ints):,})",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training 1M-param Card-Attention GpuCombatNet on {device}...", flush=True)
    model, metrics = train_gpu_net(
        ints_np, floats_np, pi_np, zf_np, zr_np,
        device=device,
        val_start=val_start,
        resume_path=(args.init_gpu_ckpt if args.resume else None),
        epochs=args.epochs,
    )
    meta = {
        "character": "IRONCLAD",
        "runs": args.runs,
        "selfplay_heart_rate": round(wins / max(1, args.runs), 4),
        "nodes": int(len(ints_np)),
        **metrics,
    }
    model.save_checkpoint(args.out, meta=meta)
    print(f"Saved GpuCombatNet to {args.out} | metrics={metrics}", flush=True)


if __name__ == "__main__":
    main()
