"""AlphaDefect-inspired Entity-Attention Candidate Scorer + Value Network (PyTorch)."""

from pathlib import Path

from rl.schema import (
    CAND_DIM, DECK_ITEM_DIM, GLOBAL_DIM, NUM_ACTION_KINDS, NUM_SCREENS, VOCAB_SIZE,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    F = None
    TORCH_AVAILABLE = False


def require_torch():
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch is required for RL training and neural inference. "
            "Install it with: uv sync --extra rl"
        )


def collate_batch(encoded_list, device="cpu"):
    """Pad variable-length deck, relic, and candidate sequences into a batched dict of tensors."""
    require_torch()
    bsz = len(encoded_list)
    max_deck = max(len(e["deck_ids"]) for e in encoded_list)
    max_rel = max(len(e["relic_ids"]) for e in encoded_list)
    max_cand = max(len(e["cand_ent_ids"]) for e in encoded_list)

    glob = torch.tensor([e["global"] for e in encoded_list], dtype=torch.float32, device=device)
    scr = torch.tensor([e["screen_id"] for e in encoded_list], dtype=torch.long, device=device)

    deck_ids = torch.zeros((bsz, max_deck), dtype=torch.long, device=device)
    deck_feats = torch.zeros((bsz, max_deck, DECK_ITEM_DIM), dtype=torch.float32, device=device)
    deck_mask = torch.zeros((bsz, max_deck), dtype=torch.bool, device=device)

    relic_ids = torch.zeros((bsz, max_rel), dtype=torch.long, device=device)
    relic_mask = torch.zeros((bsz, max_rel), dtype=torch.bool, device=device)

    cand_ent = torch.zeros((bsz, max_cand), dtype=torch.long, device=device)
    cand_kind = torch.zeros((bsz, max_cand), dtype=torch.long, device=device)
    cand_feats = torch.zeros((bsz, max_cand, CAND_DIM), dtype=torch.float32, device=device)
    cand_mask = torch.zeros((bsz, max_cand), dtype=torch.bool, device=device)

    for i, e in enumerate(encoded_list):
        nd = len(e["deck_ids"])
        deck_ids[i, :nd] = torch.tensor(e["deck_ids"], dtype=torch.long, device=device)
        deck_feats[i, :nd] = torch.tensor(e["deck_feats"], dtype=torch.float32, device=device)
        deck_mask[i, :nd] = deck_ids[i, :nd] != 0

        nr = len(e["relic_ids"])
        relic_ids[i, :nr] = torch.tensor(e["relic_ids"], dtype=torch.long, device=device)
        relic_mask[i, :nr] = relic_ids[i, :nr] != 0

        nc = len(e["cand_ent_ids"])
        cand_ent[i, :nc] = torch.tensor(e["cand_ent_ids"], dtype=torch.long, device=device)
        cand_kind[i, :nc] = torch.tensor(e["cand_kind_ids"], dtype=torch.long, device=device)
        cand_feats[i, :nc] = torch.tensor(e["cand_feats"], dtype=torch.float32, device=device)
        cand_mask[i, :nc] = True

    return {
        "global": glob,
        "screen_id": scr,
        "deck_ids": deck_ids,
        "deck_feats": deck_feats,
        "deck_mask": deck_mask,
        "relic_ids": relic_ids,
        "relic_mask": relic_mask,
        "cand_ent": cand_ent,
        "cand_kind": cand_kind,
        "cand_feats": cand_feats,
        "cand_mask": cand_mask,
    }


if TORCH_AVAILABLE:
    class AttentionPool(nn.Module):
        """Learned query attention pooling over variable-size entity sets (deck / relics)."""

        def __init__(self, dim):
            super().__init__()
            self.score = nn.Sequential(
                nn.Linear(dim, dim // 2),
                nn.SiLU(),
                nn.Linear(dim // 2, 1),
            )

        def forward(self, x, mask):
            # x: [B, N, D], mask: [B, N] (True = valid)
            logits = self.score(x).squeeze(-1)
            logits = logits.masked_fill(~mask, -1e9)
            has_any = mask.any(dim=-1, keepdim=True)
            weights = torch.softmax(logits, dim=-1)
            weights = torch.where(has_any, weights, torch.zeros_like(weights))
            return torch.bmm(weights.unsqueeze(1), x).squeeze(1)


    class OutOfCombatNet(nn.Module):
        """Unified Entity-Attention Candidate Scorer + Value Network for all out-of-combat screens."""

        def __init__(self, d_model=128, emb_dim=32, n_heads=4, dropout=0.0, global_dim=GLOBAL_DIM):
            super().__init__()
            self.global_dim = int(global_dim)
            self.config = {
                "d_model": d_model,
                "emb_dim": emb_dim,
                "n_heads": n_heads,
                "dropout": dropout,
                "global_dim": self.global_dim,
            }
            self.entity_emb = nn.Embedding(VOCAB_SIZE, emb_dim, padding_idx=0)
            self.screen_emb = nn.Embedding(NUM_SCREENS, 16)
            self.kind_emb = nn.Embedding(NUM_ACTION_KINDS, 16)

            # Deck encoder: project [entity_emb, deck_feats] -> self-attention -> attention pool
            self.deck_proj = nn.Sequential(
                nn.Linear(emb_dim + DECK_ITEM_DIM, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.SiLU(),
            )
            self.deck_attn = nn.MultiheadAttention(d_model // 2, num_heads=max(1, n_heads // 2), batch_first=True)
            self.deck_norm = nn.LayerNorm(d_model // 2)
            self.deck_pool = AttentionPool(d_model // 2)

            # Relic encoder: entity_emb -> attention pool
            self.relic_proj = nn.Sequential(
                nn.Linear(emb_dim, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.SiLU(),
            )
            self.relic_pool = AttentionPool(d_model // 2)

            # Global + Deck + Relic state trunk
            trunk_in = self.global_dim + 16 + (d_model // 2) + (d_model // 2)
            self.state_trunk = nn.Sequential(
                nn.Linear(trunk_in, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )

            # Value head V(s)
            self.value_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.SiLU(),
                nn.Linear(d_model // 2, 1),
            )

            # Candidate encoder + bilinear state-candidate scorer
            cand_in = emb_dim + 16 + 16 + CAND_DIM
            self.cand_proj = nn.Sequential(
                nn.Linear(cand_in, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            self.scorer = nn.Sequential(
                nn.Linear(d_model * 3, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, 1),
            )
            # Learnable residual prior weight on heuristic consequence score (cand_feats[..., 1] * has_prior).
            self.prior_scale = nn.Parameter(torch.tensor(0.5))

        def forward(self, batch):
            bsz, max_cand = batch["cand_ent"].shape
            scr_e = self.screen_emb(batch["screen_id"])  # [B, 16]

            # Encode deck set
            d_emb = self.entity_emb(batch["deck_ids"])
            d_h = self.deck_proj(torch.cat([d_emb, batch["deck_feats"]], dim=-1))
            key_pad = ~batch["deck_mask"]
            # Avoid all-True key_padding_mask NaN in MultiheadAttention
            safe_pad = key_pad.clone()
            all_masked = safe_pad.all(dim=-1)
            if all_masked.any():
                safe_pad[all_masked, 0] = False
            attn_out, _ = self.deck_attn(d_h, d_h, d_h, key_padding_mask=safe_pad, need_weights=False)
            d_h = self.deck_norm(d_h + attn_out)
            deck_vec = self.deck_pool(d_h, batch["deck_mask"])

            # Encode relic set
            r_h = self.relic_proj(self.entity_emb(batch["relic_ids"]))
            relic_vec = self.relic_pool(r_h, batch["relic_mask"])

            # Fuse state (backward-compatible slice/pad for legacy 36-dim Ironclad checkpoints)
            glob = batch["global"]
            if glob.shape[-1] > self.global_dim:
                glob = glob[..., :self.global_dim]
            elif glob.shape[-1] < self.global_dim:
                pad = torch.zeros((*glob.shape[:-1], self.global_dim - glob.shape[-1]), dtype=glob.dtype, device=glob.device)
                glob = torch.cat([glob, pad], dim=-1)
            state_emb = self.state_trunk(torch.cat([glob, scr_e, deck_vec, relic_vec], dim=-1))
            values = self.value_head(state_emb).squeeze(-1)  # [B]

            # Encode candidates
            c_ent = self.entity_emb(batch["cand_ent"])
            c_kind = self.kind_emb(batch["cand_kind"])
            c_scr = scr_e.unsqueeze(1).expand(bsz, max_cand, -1)
            c_h = self.cand_proj(torch.cat([c_ent, c_scr, c_kind, batch["cand_feats"]], dim=-1))

            s_exp = state_emb.unsqueeze(1).expand(bsz, max_cand, -1)
            fused = torch.cat([s_exp, c_h, s_exp * c_h], dim=-1)
            logits = self.scorer(fused).squeeze(-1)

            prior_residual = batch["cand_feats"][..., 0] * batch["cand_feats"][..., 1]
            logits = logits + self.prior_scale * prior_residual
            logits = logits.masked_fill(~batch["cand_mask"], -1e9)
            return logits, values

        @torch.no_grad()
        def select_action(self, encoded, deterministic=False, temperature=1.0, device="cpu"):
            batch = collate_batch([encoded], device=device)
            logits, value = self.forward(batch)
            num_cands = len(encoded["cand_ent_ids"])
            cand_logits = logits[0, :num_cands] / max(1e-4, temperature)
            probs = torch.softmax(cand_logits, dim=-1)
            if deterministic:
                idx = int(torch.argmax(probs).item())
                log_prob = float(torch.log(probs[idx].clamp_min(1e-12)).item())
            else:
                dist = torch.distributions.Categorical(probs=probs)
                action = dist.sample()
                idx = int(action.item())
                log_prob = float(dist.log_prob(action).item())
            return idx, log_prob, float(value[0].item())

        def save_checkpoint(self, path, meta=None):
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"version": 1, "config": self.config, "state_dict": self.state_dict(), "meta": meta or {}},
                path,
            )

        @classmethod
        def load_checkpoint(cls, path, device="cpu"):
            payload = torch.load(Path(path), map_location=device, weights_only=False)
            cfg = dict(payload["config"])
            if "global_dim" not in cfg:
                w0 = payload["state_dict"].get("state_trunk.0.weight")
                if w0 is not None:
                    d_model = int(cfg.get("d_model", 128))
                    cfg["global_dim"] = int(w0.shape[1]) - 16 - d_model
            model = cls(**cfg).to(device)
            model.load_state_dict(payload["state_dict"])
            model.eval()
            return model, payload.get("meta", {})
else:
    class OutOfCombatNet:
        def __init__(self, *args, **kwargs):
            require_torch()

        @classmethod
        def load_checkpoint(cls, *args, **kwargs):
            require_torch()
