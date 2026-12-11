"""AlphaZero-style trainer for C++ CombatNN (PUCT Policy/Value + Post-Battle Whole-Run Heart-Win Net).

Pipeline:
  1. Collects MCTS combat policy distributions + post-battle snapshots across parallel A20 runs
     using the EXACT C++ feature extractors inside `CombatNN.h` (zero train/infer skew).
  2. Trains `CombatPuctNet` (policy prior P(a|s) + fight value V(s)) and `RunWinNet`
     (whole-run Heart win probability V_run(post_battle_state)) on CUDA (RTX 4060).
  3. Exports flat little-endian float32 weights to `policies/combat_puct_nn.bin` loaded natively
     by `sts::search::CombatNN` inside C++ MCTS (`BattleScumSearcher2`).
"""

import argparse
import multiprocessing as mp
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC = 0x5354534E
VERSION = 1
G_DIM = 64
A_DIM = 32
H1 = 128
H2 = 64
HA = 64
R_DIM = 48
RH1 = 64
RH2 = 32


class CombatPuctTorchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.s1 = nn.Linear(G_DIM, H1)
        self.s2 = nn.Linear(H1, H2)
        self.val = nn.Linear(H2, 1)
        self.a1_s = nn.Linear(H2, HA, bias=True)
        self.a1_a = nn.Linear(A_DIM, HA, bias=False)
        self.a2 = nn.Linear(HA, 1)

    def encode_state(self, g):
        h = F.relu(self.s1(g))
        s2 = F.relu(self.s2(h))
        v = torch.sigmoid(self.val(s2)).squeeze(-1)
        return s2, v

    def score_actions(self, s2, a_feats):
        # s2: [B, H2], a_feats: [B, K, A_DIM]
        s_proj = self.a1_s(s2).unsqueeze(1)          # [B, 1, HA]
        a_proj = self.a1_a(a_feats)                  # [B, K, HA]
        h = F.relu(s_proj + a_proj)                  # [B, K, HA]
        return self.a2(h).squeeze(-1)                # [B, K]


class RunWinTorchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.r1 = nn.Linear(R_DIM, RH1)
        self.r2 = nn.Linear(RH1, RH2)
        self.r3 = nn.Linear(RH2, 1)

    def forward(self, x):
        h = F.relu(self.r1(x))
        h = F.relu(self.r2(h))
        return self.r3(h).squeeze(-1)


def export_combat_nn_bin(path, combat_net, run_net):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = (1 if combat_net is not None else 0) | (2 if run_net is not None else 0)
    with open(path, "wb") as f:
        f.write(struct.pack("<10I", MAGIC, VERSION, G_DIM, A_DIM, H1, H2, HA, R_DIM, RH1, RH2))
        f.write(struct.pack("<I", flags))

        def write_tensor(t):
            arr = t.detach().cpu().contiguous().numpy().astype("<f4")
            f.write(arr.tobytes())

        if combat_net is not None:
            write_tensor(combat_net.s1.weight)
            write_tensor(combat_net.s1.bias)
            write_tensor(combat_net.s2.weight)
            write_tensor(combat_net.s2.bias)
            write_tensor(combat_net.val.weight)
            write_tensor(combat_net.val.bias)
            write_tensor(combat_net.a1_s.weight)
            write_tensor(combat_net.a1_a.weight)
            write_tensor(combat_net.a1_s.bias)
            write_tensor(combat_net.a2.weight)
            write_tensor(combat_net.a2.bias)

        if run_net is not None:
            write_tensor(run_net.r1.weight)
            write_tensor(run_net.r1.bias)
            write_tensor(run_net.r2.weight)
            write_tensor(run_net.r2.bias)
            write_tensor(run_net.r3.weight)
            write_tensor(run_net.r3.bias)


def _worker_init(nn_path):
    if os.name == "nt" and os.path.isdir(r"C:\msys64\ucrt64\bin"):
        os.add_dll_directory(r"C:\msys64\ucrt64\bin")
    if nn_path and os.path.isfile(nn_path):
        import slaythespire as sts
        if hasattr(sts, "load_combat_nn_bytes"):
            with open(nn_path, "rb") as f:
                sts.load_combat_nn_bytes(f.read())
        elif hasattr(sts, "load_combat_nn"):
            sts.load_combat_nn(nn_path)


def _collect_run(args):
    seed, mcts_sims, use_rl, max_nodes_per_fight = args
    import slaythespire as sts
    from local_policy import DEFAULT_POLICY_DIR, load_policies, choose_action, fallback_action, candidates
    from rl.lightspeed_env import LightspeedIroncladEnv
    from rl.policy import load_rl_policy

    models = load_policies(DEFAULT_POLICY_DIR, DEFAULT_POLICY_DIR / "heart-expanded.json")
    rl_pol = load_rl_policy(DEFAULT_POLICY_DIR / "rl_ironclad_a20.pt", device="cpu") if use_rl else None

    env = LightspeedIroncladEnv(seed=seed, ascension=20, mcts_sims=mcts_sims)
    combat_rows = []
    post_feats = []

    orig_run_combat = env._run_cpp_combat

    def _traced_combat():
        hp_before = int(env.gc.cur_hp)
        floor = int(env.gc.floor_num)
        act = int(env.gc.act)
        room = str(env.gc.cur_room).split(".")[-1]
        data = env.agent.play_battle_puct_data(env.gc, max_nodes_per_fight)
        hp_after = int(env.gc.cur_hp)
        env.combat_history.append({
            "act": act,
            "floor": floor,
            "room_type": "MonsterRoomElite" if room == "ELITE" else "MonsterRoomBoss" if room == "BOSS" else "MonsterRoom",
            "hp_loss": max(0, hp_before - hp_after),
        })
        for row in data["nodes"]:
            combat_rows.append((
                np.asarray(row["g"], dtype=np.float32),
                np.asarray(row["a"], dtype=np.float32),
                np.asarray(row["pi"], dtype=np.float32),
                float(row["z"]),
            ))
        if data["won"] and data["post_r"]:
            post_feats.append(np.asarray(data["post_r"], dtype=np.float32))

    env._run_cpp_combat = _traced_combat
    state, _ = env.reset(seed=seed)
    done = False
    while not done:
        opts = candidates(state)
        if not opts:
            break
        sel = choose_action(state, models, rl_policy=rl_pol)
        ch = sel[0] if sel else (fallback_action(state) or opts[0])
        state, _, done, _ = env.step(ch)

    fl = int(env.gc.floor_num)
    heart_win = 1.0 if (env.gc.outcome == sts.GameOutcome.PLAYER_VICTORY and fl >= 55) else 0.0
    return heart_win, fl, combat_rows, post_feats


def train_models(combat_rows, post_rows, device, epochs_combat=18, epochs_run=25):
    # 1. Train RunWinTorchNet (post-battle -> P(HeartWin))
    run_net = RunWinTorchNet().to(device)
    if len(post_rows) >= 100:
        X_r = np.stack([x[0] for x in post_rows], axis=0)
        y_r = np.asarray([x[1] for x in post_rows], dtype=np.float32)
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(X_r))
        split = int(len(X_r) * 0.9)
        tr_idx, va_idx = perm[:split], perm[split:]

        X_tr = torch.from_numpy(X_r[tr_idx]).to(device)
        y_tr = torch.from_numpy(y_r[tr_idx]).to(device)
        X_va = torch.from_numpy(X_r[va_idx]).to(device)
        y_va = torch.from_numpy(y_r[va_idx]).to(device)

        opt = torch.optim.AdamW(run_net.parameters(), lr=2e-3, weight_decay=1e-4)
        bs = 256
        best_val = 1e9
        best_sd = None
        for ep in range(epochs_run):
            run_net.train()
            order = torch.randperm(len(X_tr), device=device)
            for i in range(0, len(X_tr), bs):
                idx = order[i:i + bs]
                loss = F.binary_cross_entropy_with_logits(run_net(X_tr[idx]), y_tr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            run_net.eval()
            with torch.no_grad():
                va_logits = run_net(X_va)
                va_loss = F.binary_cross_entropy_with_logits(va_logits, y_va).item()
                va_acc = ((torch.sigmoid(va_logits) >= 0.5).float() == y_va).float().mean().item()
                if va_loss < best_val:
                    best_val = va_loss
                    best_sd = {k: v.detach().cpu().clone() for k, v in run_net.state_dict().items()}
        if best_sd is not None:
            run_net.load_state_dict(best_sd)
        print(f"RunWinNet trained on {len(X_tr)} samples | val BCE={best_val:.4f} acc={100*va_acc:.1f}% (base={100*y_r.mean():.1f}%)")
    else:
        run_net = None

    # 2. Train CombatPuctTorchNet (MCTS policy prior + fight value)
    combat_net = CombatPuctTorchNet().to(device)
    if len(combat_rows) >= 200:
        max_k = min(24, max(r[1].shape[0] for r in combat_rows))
        filtered = [r for r in combat_rows if 2 <= r[1].shape[0] <= max_k]
        N = len(filtered)
        G = np.zeros((N, G_DIM), dtype=np.float32)
        A = np.zeros((N, max_k, A_DIM), dtype=np.float32)
        PI = np.zeros((N, max_k), dtype=np.float32)
        MASK = np.zeros((N, max_k), dtype=np.bool_)
        Z = np.zeros((N,), dtype=np.float32)
        for i, (g, a, pi, z) in enumerate(filtered):
            k = a.shape[0]
            G[i] = g
            A[i, :k] = a
            PI[i, :k] = pi
            MASK[i, :k] = True
            Z[i] = z

        rng = np.random.default_rng(123)
        perm = rng.permutation(N)
        split = int(N * 0.92)
        tr_idx, va_idx = perm[:split], perm[split:]

        G_t = torch.from_numpy(G).to(device)
        A_t = torch.from_numpy(A).to(device)
        PI_t = torch.from_numpy(PI).to(device)
        M_t = torch.from_numpy(MASK).to(device)
        Z_t = torch.from_numpy(Z).to(device)

        opt = torch.optim.AdamW(combat_net.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_combat)
        bs = 256
        best_val = 1e9
        best_sd = None
        for ep in range(epochs_combat):
            combat_net.train()
            order = torch.from_numpy(rng.permutation(tr_idx)).to(device)
            for i in range(0, len(order), bs):
                idx = order[i:i + bs]
                s2, v = combat_net.encode_state(G_t[idx])
                logits = combat_net.score_actions(s2, A_t[idx]).masked_fill(~M_t[idx], -1e9)
                log_p = F.log_softmax(logits, dim=-1)
                pol_loss = -(PI_t[idx] * log_p).sum(dim=-1).mean()
                val_loss = F.mse_loss(v, Z_t[idx])
                loss = pol_loss + 0.6 * val_loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(combat_net.parameters(), 2.0)
                opt.step()
            sched.step()
            combat_net.eval()
            with torch.no_grad():
                v_idx = torch.from_numpy(va_idx).to(device)
                s2, v = combat_net.encode_state(G_t[v_idx])
                logits = combat_net.score_actions(s2, A_t[v_idx]).masked_fill(~M_t[v_idx], -1e9)
                log_p = F.log_softmax(logits, dim=-1)
                p_loss = -(PI_t[v_idx] * log_p).sum(dim=-1).mean().item()
                v_loss = F.mse_loss(v, Z_t[v_idx]).item()
                top1 = (logits.argmax(dim=-1) == PI_t[v_idx].argmax(dim=-1)).float().mean().item()
                tot = p_loss + 0.6 * v_loss
                if tot < best_val:
                    best_val = tot
                    best_sd = {k: val.detach().cpu().clone() for k, val in combat_net.state_dict().items()}
        if best_sd is not None:
            combat_net.load_state_dict(best_sd)
        print(f"CombatPuctNet trained on {len(tr_idx)} nodes | val pol={p_loss:.4f} val_mse={v_loss:.4f} top1={100*top1:.1f}%")
    else:
        combat_net = None

    return combat_net, run_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=400, help="Number of full A20 runs to collect")
    ap.add_argument("--seed-start", type=int, default=100000)
    ap.add_argument("--mcts-sims", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-nodes-per-fight", type=int, default=12)
    ap.add_argument("--init-nn", type=str, default="")
    ap.add_argument("--rules-only", action="store_true", help="Collect runs using upgraded Rules macro policy only")
    ap.add_argument("--out", type=str, default="policies/combat_puct_nn.bin")
    args = ap.parse_args()

    t0 = time.time()
    ctx = mp.get_context("spawn")
    tasks = [
        (args.seed_start + i, args.mcts_sims, (False if args.rules_only else (i % 2 == 0)), args.max_nodes_per_fight)
        for i in range(args.runs)
    ]
    combat_rows = []
    post_rows = []
    wins = 0
    floors = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(args.init_nn,),
    ) as ex:
        for heart_win, fl, c_rows, p_feats in ex.map(_collect_run, tasks):
            wins += int(heart_win > 0.5)
            floors.append(fl)
            combat_rows.extend(c_rows)
            for pf in p_feats:
                post_rows.append((pf, heart_win))

    dt = time.time() - t0
    print(
        f"Collected {args.runs} A20 runs in {dt:.1f}s | Heart={wins}/{args.runs} ({100*wins/args.runs:.1f}%) "
        f"| MeanFloor={np.mean(floors):.2f} | combat_nodes={len(combat_rows)} | post_battles={len(post_rows)}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training CombatPuctNet + RunWinNet on {device}...")
    combat_net, run_net = train_models(combat_rows, post_rows, device=device)
    export_combat_nn_bin(args.out, combat_net, run_net)
    print(f"Exported C++ AlphaZero weights to {args.out} ({Path(args.out).stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
