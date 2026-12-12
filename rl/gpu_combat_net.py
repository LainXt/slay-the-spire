"""RTX 4060 FP16 Card-Attention Neural Network for Batched C++ GPU MCTS.

Encodes the FULL combat state (global state + exact hand cards with meta + draw/discard/exhaust
card multisets + exact monsters & intents + legal action card/target/potion consequences)
into:
  - Policy prior P(a | s) over up to 24 legal actions
  - Mid-fight outcome quality value V_fight(s) in [0, 1]
  - Whole-run Heart win probability V_run(s) in [0, 1]

Designed to execute at 200k-500k evals/sec on RTX 4060 in FP16 with batched C++ Virtual-Loss MCTS.
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

G_DIM = 64
MAX_HAND = 10
HAND_META_DIM = 4
MAX_DRAW = 24
MAX_DISCARD = 24
MAX_EXHAUST = 16
MAX_MONSTERS = 5
MON_DIM = 14
MAX_ACTIONS = 24
A_DIM = 32
CARD_VOCAB = 420
MONSTER_VOCAB = 96


class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.15):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x):
        h = self.drop(F.silu(self.ln1(self.fc1(x))))
        h = self.ln2(self.fc2(h))
        return F.silu(x + h)


class MaskedAttnPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim, 1)

    def forward(self, x, mask):
        # x: [B, N, D], mask: [B, N] bool
        scores = self.gate(x).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(scores, dim=-1)
        has_any = mask.any(dim=-1, keepdim=True)
        w = torch.where(has_any, w, torch.zeros_like(w))
        return torch.bmm(w.unsqueeze(1), x).squeeze(1)


class GpuCombatNet(nn.Module):
    """~1.1M-parameter Card-Attention + Residual Network for RTX 4060 FP16 Batched MCTS."""

    def __init__(self, d_model=320, card_emb_dim=48, mon_emb_dim=32, n_blocks=3):
        super().__init__()
        self.config = {
            "d_model": d_model,
            "card_emb_dim": card_emb_dim,
            "mon_emb_dim": mon_emb_dim,
            "n_blocks": n_blocks,
        }
        self.card_emb = nn.Embedding(CARD_VOCAB, card_emb_dim, padding_idx=0)
        self.mon_emb = nn.Embedding(MONSTER_VOCAB, mon_emb_dim, padding_idx=0)

        # Hand encoder (exact cards + cost/upgraded/exhaust/playable)
        self.hand_proj = nn.Sequential(
            nn.Linear(card_emb_dim + HAND_META_DIM, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
        )
        self.hand_pool = MaskedAttnPool(96)

        # Draw / Discard / Exhaust pile encoders (mean + max bag-of-cards embeddings)
        self.draw_proj = nn.Sequential(nn.Linear(card_emb_dim * 2, 64), nn.SiLU())
        self.disc_proj = nn.Sequential(nn.Linear(card_emb_dim * 2, 64), nn.SiLU())
        self.exh_proj = nn.Sequential(nn.Linear(card_emb_dim * 2, 48), nn.SiLU())

        # Monster set encoder
        self.mon_proj = nn.Sequential(
            nn.Linear(mon_emb_dim + MON_DIM, 80),
            nn.SiLU(),
            nn.Linear(80, 80),
            nn.SiLU(),
        )
        self.mon_pool = MaskedAttnPool(80)

        trunk_in = G_DIM + 96 + 64 + 64 + 48 + 80  # 416
        self.in_proj = nn.Sequential(
            nn.Linear(trunk_in, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResBlock(d_model) for _ in range(n_blocks)])

        # Value heads
        self.v_fight_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.v_run_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

        # Action policy head (state FiLM-gated nonlinear state x action synergy!)
        self.act_state_proj = nn.Linear(d_model, 160, bias=True)
        self.act_state_gate = nn.Linear(d_model, 160, bias=True)
        self.act_feat_proj = nn.Linear(card_emb_dim + A_DIM, 160, bias=False)
        self.act_out = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(160, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def _pool_pile(self, ids, proj):
        # ids: [B, L] long, 0 = pad
        mask = ids > 0
        emb = self.card_emb(ids.clamp(0, CARD_VOCAB - 1))  # [B, L, E]
        m_f = mask.unsqueeze(-1).to(emb.dtype)
        denom = m_f.sum(dim=1).clamp_min(1.0)
        mean_e = (emb * m_f).sum(dim=1) / denom
        max_e = emb.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        has_any = mask.any(dim=1, keepdim=True)
        max_e = torch.where(has_any, max_e, torch.zeros_like(max_e))
        return proj(torch.cat([mean_e, max_e], dim=-1))

    def forward(self, g, hand_ids, hand_meta, draw_ids, disc_ids, exh_ids, mon_ids, mon_f, act_cids, act_f, act_cnt):
        # Hand
        h_mask = hand_ids > 0
        h_emb = self.card_emb(hand_ids.clamp(0, CARD_VOCAB - 1))
        h_vec = self.hand_pool(self.hand_proj(torch.cat([h_emb, hand_meta], dim=-1)), h_mask)

        # Piles
        d_vec = self._pool_pile(draw_ids, self.draw_proj)
        c_vec = self._pool_pile(disc_ids, self.disc_proj)
        e_vec = self._pool_pile(exh_ids, self.exh_proj)

        # Monsters
        m_mask = mon_ids > 0
        m_emb = self.mon_emb(mon_ids.clamp(0, MONSTER_VOCAB - 1))
        m_vec = self.mon_pool(self.mon_proj(torch.cat([m_emb, mon_f], dim=-1)), m_mask)

        x = self.in_proj(torch.cat([g, h_vec, d_vec, c_vec, e_vec, m_vec], dim=-1))
        for blk in self.blocks:
            x = blk(x)

        v_fight_logit = self.v_fight_head(x).squeeze(-1)
        # Detach trunk for whole-run win prediction so per-seed run labels never overfit/corrupt combat features!
        v_run_logit = self.v_run_head(x.detach()).squeeze(-1)

        # Action policy logits [B, MAX_ACTIONS] with FiLM multiplicative state x action modulation
        s_proj = self.act_state_proj(x).unsqueeze(1)  # [B, 1, 160]
        s_gate = torch.tanh(self.act_state_gate(x)).unsqueeze(1)  # [B, 1, 160]
        a_emb = self.card_emb(act_cids.clamp(0, CARD_VOCAB - 1))  # [B, K, E]
        a_proj = self.act_feat_proj(torch.cat([a_emb, act_f], dim=-1))  # [B, K, 160]
        logits = self.act_out(s_proj + a_proj * (1.0 + s_gate)).squeeze(-1)  # [B, K]

        ar = torch.arange(logits.shape[1], device=logits.device).unsqueeze(0)
        a_mask = ar < act_cnt.unsqueeze(1)
        logits = logits.masked_fill(~a_mask, -1e4)
        return logits, v_fight_logit, v_run_logit

    def save_checkpoint(self, path, meta=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"version": 1, "config": self.config, "state_dict": self.state_dict(), "meta": meta or {}},
            path,
        )

    @classmethod
    def load_checkpoint(cls, path, device="cuda"):
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        model = cls(**payload["config"]).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, payload.get("meta", {})


INT_ROW_DIM = MAX_HAND + MAX_DRAW + MAX_DISCARD + MAX_EXHAUST + MAX_MONSTERS + MAX_ACTIONS + 1  # 104
FLOAT_ROW_DIM = G_DIM + MAX_HAND * HAND_META_DIM + MAX_MONSTERS * MON_DIM + MAX_ACTIONS * A_DIM  # 942
OUT_ROW_DIM = MAX_ACTIONS + 2  # 26: [priors(24), v_fight, v_run]


class GpuInferenceService:
    """Blazing-fast CUDA-Graph FP16 evaluator callable from C++ Batched MCTS via pybind11.

    Uses only 2 packed H2D copies (`ints[B, 104]` + `floats[B, 942]`), 1 CUDA Graph replay,
    and 1 packed D2H copy (`out[B, 26]`) — eliminating 90% of Python eager dispatch overhead!
    """

    def __init__(self, checkpoint_path, device=None, use_fp16=True, max_batch=256):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.max_batch = int(max_batch)
        self.model, self.meta = GpuCombatNet.load_checkpoint(checkpoint_path, device=self.device)
        self.model.eval()
        if self.use_fp16:
            self.model.half()
        self._graphs = {}
        if self.device.type == "cuda":
            for bsz in (32, 64, 128, 256):
                if bsz <= self.max_batch:
                    self._capture_graph(bsz)

    def _unpack_and_forward(self, t_ints, t_floats):
        dtype = torch.float16 if self.use_fp16 else torch.float32
        f = t_floats.to(dtype)
        i = t_ints.long()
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

        logits, vf_logit, vr_logit = self.model(
            g, h_ids, h_meta, d_ids, c_ids, e_ids, m_ids, m_f, a_cids, a_f, a_cnt
        )
        priors = torch.softmax(logits.float(), dim=-1)
        vf = torch.sigmoid(vf_logit.float()).unsqueeze(-1)
        vr = torch.sigmoid(vr_logit.float()).unsqueeze(-1)
        return torch.cat([priors, vf, vr], dim=-1)

    def _capture_graph(self, bsz):
        dev = self.device
        s_ints = torch.zeros((bsz, INT_ROW_DIM), device=dev, dtype=torch.int32)
        s_ints[:, 103] = 1
        s_floats = torch.zeros((bsz, FLOAT_ROW_DIM), device=dev, dtype=torch.float32)
        # Pinned host staging buffers for zero-copy DMA H2D / D2H
        h_ints = torch.zeros((bsz, INT_ROW_DIM), dtype=torch.int32, pin_memory=True)
        h_floats = torch.zeros((bsz, FLOAT_ROW_DIM), dtype=torch.float32, pin_memory=True)
        h_out = torch.zeros((bsz, OUT_ROW_DIM), dtype=torch.float32, pin_memory=True)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.inference_mode():
                for _ in range(3):
                    _ = self._unpack_and_forward(s_ints, s_floats)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.inference_mode():
                s_out = self._unpack_and_forward(s_ints, s_floats)
        torch.cuda.synchronize()
        self._graphs[bsz] = (graph, s_ints, s_floats, s_out, h_ints, h_floats, h_out)

    @torch.inference_mode()
    def eval_packed(self, ints_np, floats_np):
        """Evaluate packed contiguous numpy arrays:
          ints_np:   [B, 104] int32
          floats_np: [B, 942] float32
        Returns contiguous float32 numpy array [B, 26] = [priors(24), v_fight, v_run].
        """
        n = int(ints_np.shape[0])
        if n == 0:
            return np.zeros((0, OUT_ROW_DIM), dtype=np.float32)

        if self._graphs:
            # Pick smallest captured bucket >= n (or process in chunks of max_batch)
            buckets = sorted(self._graphs.keys())
            max_b = buckets[-1]
            if n > max_b:
                out = np.empty((n, OUT_ROW_DIM), dtype=np.float32)
                for off in range(0, n, max_b):
                    end = min(n, off + max_b)
                    out[off:end] = self.eval_packed(ints_np[off:end], floats_np[off:end])
                return out
            bsz = next(b for b in buckets if b >= n)
            graph, s_ints, s_floats, s_out, h_ints, h_floats, h_out = self._graphs[bsz]
            h_ints[:n].copy_(torch.from_numpy(ints_np))
            h_floats[:n].copy_(torch.from_numpy(floats_np))
            if n < bsz:
                h_ints[n:].zero_()
                h_ints[n:, 103] = 1
                h_floats[n:].zero_()
            s_ints.copy_(h_ints, non_blocking=True)
            s_floats.copy_(h_floats, non_blocking=True)
            graph.replay()
            h_out.copy_(s_out, non_blocking=False)
            return h_out[:n].numpy().copy()

        t_ints = torch.from_numpy(ints_np).to(self.device)
        t_floats = torch.from_numpy(floats_np).to(self.device)
        return self._unpack_and_forward(t_ints, t_floats).cpu().numpy()
