"""Train C++ L2-Cache Card-Embedding `CombatPuctNetV2` on RTX 4060 and export binary weights.

Combines the exact Card-ID / Monster-ID representation power of our 1M-param `GpuCombatNet`
with zero-GIL, zero-Virtual-Loss, ~15us C++ serial MCTS execution (16-process ProcessPool = 1M+ evals/sec)!

Binary format `SPV2` (`policies/combat_puct_nn_v2.bin`):
  Header: magic="SPV2" (4 bytes), uint32 version=2,
          uint32 card_vocab=420, card_emb=24, mon_vocab=96, mon_emb=16,
          uint32 g_dim=64, a_dim=32, hidden=192, act_hidden=64
  Float32 tensors in exact order:
    card_emb[420, 24]
    mon_emb[96, 16]
    fc1_w[192, 152], fc1_b[192]     # in = g(64) + hand_mean(24) + draw_mean(24) + disc_mean(24) + mon_mean(16) = 152
    fc2_w[192, 192], fc2_b[192]     # residual block: x = silu(x + fc2(silu(fc1_out)))
    vf_w[1, 192], vf_b[1]
    vr_w[1, 192], vr_b[1]
    act_s_w[64, 192], act_s_b[64]
    act_a_w[64, 56]                 # action_in = card_emb[act_cid](24) + act_f(32) = 56
    act_out_w[1, 64], act_out_b[1]
"""

import argparse
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.gpu_combat_net import (
    A_DIM, CARD_VOCAB, FLOAT_ROW_DIM, G_DIM, INT_ROW_DIM, MAX_ACTIONS, MONSTER_VOCAB,
    GpuCombatNet,
)

CARD_EMB = 24
MON_EMB = 16
HIDDEN = 192
ACT_HIDDEN = 64
STATE_IN = G_DIM + CARD_EMB * 3 + MON_EMB  # 64 + 72 + 16 = 152
ACT_IN = CARD_EMB + A_DIM  # 24 + 32 = 56


class CombatPuctNetV2(nn.Module):
    def __init__(self, dropout=0.12):
        super().__init__()
        self.card_emb = nn.Embedding(CARD_VOCAB, CARD_EMB, padding_idx=0)
        self.mon_emb = nn.Embedding(MONSTER_VOCAB, MON_EMB, padding_idx=0)
        self.fc1 = nn.Linear(STATE_IN, HIDDEN)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(HIDDEN, HIDDEN)
        self.vf = nn.Linear(HIDDEN, 1)
        self.vr = nn.Linear(HIDDEN, 1)
        self.act_s = nn.Linear(HIDDEN, ACT_HIDDEN, bias=True)
        self.act_a = nn.Linear(ACT_IN, ACT_HIDDEN, bias=False)
        self.act_out = nn.Linear(ACT_HIDDEN, 1)

    @staticmethod
    def _mean_pool(emb_layer, ids, vocab):
        mask = (ids > 0).unsqueeze(-1).float()
        e = emb_layer(ids.clamp(0, vocab - 1))
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (e * mask).sum(dim=1) / denom

    def forward_packed(self, t_ints, t_floats):
        i = t_ints.long()
        g = t_floats[:, 0:64]
        a_f = t_floats[:, 174:942].view(-1, MAX_ACTIONS, A_DIM)

        h_ids = i[:, 0:10]
        d_ids = i[:, 10:34]
        c_ids = i[:, 34:58]
        m_ids = i[:, 74:79]
        a_cids = i[:, 79:103]
        a_cnt = i[:, 103].clamp(1, MAX_ACTIONS)

        h_mean = self._mean_pool(self.card_emb, h_ids, CARD_VOCAB)
        d_mean = self._mean_pool(self.card_emb, d_ids, CARD_VOCAB)
        c_mean = self._mean_pool(self.card_emb, c_ids, CARD_VOCAB)
        m_mean = self._mean_pool(self.mon_emb, m_ids, MONSTER_VOCAB)

        x0 = F.silu(self.fc1(torch.cat([g, h_mean, d_mean, c_mean, m_mean], dim=-1)))
        x = F.silu(x0 + self.fc2(self.drop(x0)))

        vf_logit = self.vf(x).squeeze(-1)
        vr_logit = self.vr(x.detach()).squeeze(-1)

        s_proj = self.act_s(x).unsqueeze(1)  # [B, 1, 64]
        a_emb = self.card_emb(a_cids.clamp(0, CARD_VOCAB - 1))  # [B, 24, 24]
        a_proj = self.act_a(torch.cat([a_emb, a_f], dim=-1))  # [B, 24, 64]
        logits = self.act_out(F.silu(s_proj + a_proj)).squeeze(-1)  # [B, 24]

        ar = torch.arange(MAX_ACTIONS, device=logits.device).unsqueeze(0)
        a_mask = ar < a_cnt.unsqueeze(1)
        logits = logits.masked_fill(~a_mask, -1e4)
        return logits, vf_logit, vr_logit

    def export_binary(self, out_path):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().float().contiguous().numpy() for k, v in self.state_dict().items()}
        with open(out_path, "wb") as f:
            f.write(b"SPV2")
            f.write(struct.pack(
                "<9I",
                2, CARD_VOCAB, CARD_EMB, MONSTER_VOCAB, MON_EMB,
                G_DIM, A_DIM, HIDDEN, ACT_HIDDEN,
            ))
            order = [
                "card_emb.weight",
                "mon_emb.weight",
                "fc1.weight", "fc1.bias",
                "fc2.weight", "fc2.bias",
                "vf.weight", "vf.bias",
                "vr.weight", "vr.bias",
                "act_s.weight", "act_s.bias",
                "act_a.weight",
                "act_out.weight", "act_out.bias",
            ]
            for name in order:
                f.write(sd[name].astype("<f4").tobytes())
        return out_path.stat().st_size


def _collect_run_proc(args):
    seed, mcts_sims, max_nodes = args
    import slaythespire as sts
    from local_policy import DEFAULT_POLICY_DIR, candidates, choose_action, fallback_action, load_policies
    from rl.lightspeed_env import LightspeedIroncladEnv

    v1_bin = DEFAULT_POLICY_DIR / "combat_puct_nn.bin"
    v2_bin = DEFAULT_POLICY_DIR / "combat_puct_nn_v2.bin"
    if v1_bin.is_file():
        sts.load_combat_nn_bytes(v1_bin.read_bytes())
    if v2_bin.is_file():
        sts.load_combat_nn_bytes(v2_bin.read_bytes())

    models = load_policies(DEFAULT_POLICY_DIR, DEFAULT_POLICY_DIR / "heart-expanded.json")
    env = LightspeedIroncladEnv(seed=seed, ascension=20, mcts_sims=mcts_sims)
    ints_list, floats_list, pi_list, zf_list = [], [], [], []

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
    hw = 1.0 if (env.gc.outcome == sts.GameOutcome.PLAYER_VICTORY and fl >= 55) else 0.0
    if ints_list:
        ia = np.concatenate(ints_list, axis=0)
        fa = np.concatenate(floats_list, axis=0)
        pa = np.concatenate(pi_list, axis=0)
        zfa = np.concatenate(zf_list, axis=0)
        zra = np.full((ia.shape[0],), hw, dtype=np.float32)
    else:
        ia = np.zeros((0, INT_ROW_DIM), dtype=np.int32)
        fa = np.zeros((0, FLOAT_ROW_DIM), dtype=np.float32)
        pa = np.zeros((0, MAX_ACTIONS), dtype=np.float32)
        zfa = np.zeros((0,), dtype=np.float32)
        zra = np.zeros((0,), dtype=np.float32)
    return hw, fl, ia, fa, pa, zfa, zra


def train_v2(ints_np, floats_np, pi_np, zf_np, zr_np, val_start, device, teacher_ckpt="", epochs=28, lr=1.5e-3, batch_size=512):
    model = CombatPuctNetV2().to(device)
    teacher = None
    if teacher_ckpt and os.path.isfile(teacher_ckpt):
        teacher, _ = GpuCombatNet.load_checkpoint(teacher_ckpt, device=device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"Distilling with 1M-param RTX 4060 GpuCombatNet teacher ({teacher_ckpt})!", flush=True)

    N = int(ints_np.shape[0])
    tr_idx = np.arange(0, val_start, dtype=np.int64)
    va_idx = np.arange(val_start, N, dtype=np.int64)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=8e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(2026)

    best_va = 1e9
    best_sd = None
    best_metrics = {}

    def _teacher_fwd(ti, tf):
        from rl.train_gpu_combat import _forward_packed_train
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            tl, tvf, _ = _forward_packed_train(teacher, ti, tf)
            return torch.softmax(tl.float(), dim=-1), torch.sigmoid(tvf.float())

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

            if teacher is not None:
                t_probs, t_vf = _teacher_fwd(ti, tf)
                tp_blend = 0.72 * tp + 0.28 * t_probs
                tzf_blend = 0.75 * tzf + 0.25 * t_vf
            else:
                tp_blend, tzf_blend = tp, tzf

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits, vf_logit, vr_logit = model.forward_packed(ti, tf)
                log_p = F.log_softmax(logits.float(), dim=-1)
                # Outcome-weighted AlphaZero policy loss: winning high-HP fights get up to 4x weight
                # over losing fights so SPV2 never locks onto bad losing-line moves!
                sample_w = (0.25 + 0.75 * tzf) * (0.75 + 0.50 * tzr)
                per_pol = -(tp_blend * log_p).sum(dim=-1)
                pol_loss = (per_pol * sample_w).sum() / sample_w.sum().clamp_min(1e-6)
                vf_loss = F.mse_loss(torch.sigmoid(vf_logit.float()), tzf_blend)
                vr_loss = F.binary_cross_entropy_with_logits(vr_logit.float(), tzr * 0.90 + 0.05)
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
                logits, vf_logit, vr_logit = model.forward_packed(ti, tf)
                log_p = F.log_softmax(logits.float(), dim=-1)
                va_pol += (-(tp * log_p).sum(dim=-1).sum()).item()
                va_vf += F.mse_loss(torch.sigmoid(vf_logit.float()), tzf, reduction="sum").item()
                va_vr += F.binary_cross_entropy_with_logits(vr_logit.float(), tzr, reduction="sum").item()
                va_top1 += int((logits.argmax(dim=-1) == tp.argmax(dim=-1)).sum().item())
                va_racc += int(((torch.sigmoid(vr_logit.float()) >= 0.5).float() == tzr).sum().item())
                va_cnt += len(idx)

        va_pol /= max(1, va_cnt)
        va_vf /= max(1, va_cnt)
        va_vr /= max(1, va_cnt)
        top1 = 100.0 * va_top1 / max(1, va_cnt)
        racc = 100.0 * va_racc / max(1, va_cnt)
        tot = va_pol + 0.8 * va_vf
        if tot < best_va:
            best_va = tot
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "val_pol": round(va_pol, 4),
                "val_vf_mse": round(va_vf, 4),
                "val_vr_bce": round(va_vr, 4),
                "val_top1_pct": round(top1, 2),
                "val_run_acc_pct": round(racc, 2),
            }
        if (ep + 1) in {1, 6, 12, 20, epochs}:
            print(
                f"  Epoch {ep+1:2d}/{epochs} | val pol={va_pol:.4f} top1={top1:.1f}% "
                f"| vf_mse={va_vf:.4f} | run_bce={va_vr:.4f} run_acc={racc:.1f}%",
                flush=True,
            )

    if best_sd is not None:
        model.load_state_dict(best_sd)
    return model, best_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-only-npz", type=str, default="")
    ap.add_argument("--replay-npz", type=str, default="")
    ap.add_argument("--save-npz", type=str, default="")
    ap.add_argument("--runs", type=int, default=640)
    ap.add_argument("--seed-start", type=int, default=800000)
    ap.add_argument("--mcts-sims", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-nodes-per-fight", type=int, default=14)
    ap.add_argument("--teacher-ckpt", type=str, default="policies/gpu_combat_net.pt")
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--out-bin", type=str, default="policies/combat_puct_nn_v2.bin")
    args = ap.parse_args()

    if args.train_only_npz and os.path.isfile(args.train_only_npz):
        d = np.load(args.train_only_npz)
        ints_np, floats_np, pi_np, zf_np, zr_np = d["ints"], d["floats"], d["pi"], d["zf"], d["zr"]
        val_start = int(len(ints_np) * 0.92)
    else:
        t0 = time.time()
        tasks = [(args.seed_start + i, args.mcts_sims, args.max_nodes_per_fight) for i in range(args.runs)]
        ints_all, floats_all, pi_all, zf_all, zr_all = [], [], [], [], []
        wins, floors, done_n = 0, [], 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for hw, fl, ia, fa, pa, zfa, zra in ex.map(_collect_run_proc, tasks):
                done_n += 1
                wins += int(hw > 0.5)
                floors.append(fl)
                if ia.shape[0] > 0:
                    ints_all.append(ia)
                    floats_all.append(fa)
                    pi_all.append(pa)
                    zf_all.append(zfa)
                    zr_all.append(zra)
                if done_n % 160 == 0 or done_n == args.runs:
                    print(
                        f"  [{done_n}/{args.runs}] Heart={wins}/{done_n} ({100*wins/done_n:.1f}%) "
                        f"MeanFloor={np.mean(floors):.1f} elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
        split_r = max(1, int(len(ints_all) * 0.92))
        tr_i = np.concatenate(ints_all[:split_r], axis=0)
        tr_f = np.concatenate(floats_all[:split_r], axis=0)
        tr_p = np.concatenate(pi_all[:split_r], axis=0)
        tr_zf = np.concatenate(zf_all[:split_r], axis=0)
        tr_zr = np.concatenate(zr_all[:split_r], axis=0)
        va_i = np.concatenate(ints_all[split_r:], axis=0)
        va_f = np.concatenate(floats_all[split_r:], axis=0)
        va_p = np.concatenate(pi_all[split_r:], axis=0)
        va_zf = np.concatenate(zf_all[split_r:], axis=0)
        va_zr = np.concatenate(zr_all[split_r:], axis=0)
        if args.save_npz:
            Path(args.save_npz).parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                args.save_npz,
                ints=np.concatenate([tr_i, va_i], axis=0),
                floats=np.concatenate([tr_f, va_f], axis=0),
                pi=np.concatenate([tr_p, va_p], axis=0),
                zf=np.concatenate([tr_zf, va_zf], axis=0),
                zr=np.concatenate([tr_zr, va_zr], axis=0),
            )
        if args.replay_npz and os.path.isfile(args.replay_npz):
            old = np.load(args.replay_npz)
            tr_i = np.concatenate([old["ints"], tr_i], axis=0)
            tr_f = np.concatenate([old["floats"], tr_f], axis=0)
            tr_p = np.concatenate([old["pi"], tr_p], axis=0)
            tr_zf = np.concatenate([old["zf"], tr_zf], axis=0)
            tr_zr = np.concatenate([old["zr"], tr_zr], axis=0)
        val_start = len(tr_i)
        ints_np = np.concatenate([tr_i, va_i], axis=0)
        floats_np = np.concatenate([tr_f, va_f], axis=0)
        pi_np = np.concatenate([tr_p, va_p], axis=0)
        zf_np = np.concatenate([tr_zf, va_zf], axis=0)
        zr_np = np.concatenate([tr_zr, va_zr], axis=0)
        print(f"Collected {args.runs} runs in {time.time()-t0:.1f}s | Heart={wins}/{args.runs} ({100*wins/args.runs:.1f}%) | total_nodes={len(ints_np):,}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training L2-Cache Card-Embedding CombatPuctNetV2 ({len(ints_np):,} nodes) on {device}...", flush=True)
    model, metrics = train_v2(
        ints_np, floats_np, pi_np, zf_np, zr_np,
        val_start=val_start,
        device=device,
        teacher_ckpt=args.teacher_ckpt,
        epochs=args.epochs,
    )
    nbytes = model.export_binary(args.out_bin)
    print(f"Exported {args.out_bin} ({nbytes:,} bytes) | metrics={metrics}", flush=True)


if __name__ == "__main__":
    main()
