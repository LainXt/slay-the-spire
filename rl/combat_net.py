"""Entity-Attention Neural In-Combat Policy (`CombatNet`) for solver-free Slay the Spire 1 combat.

Shared identically between C++ `sts.BattleSession` training/eval and live CommunicationMod combat.
"""

from pathlib import Path

from canonical_ids import CHARACTER_ORDER, canonical_card_base
from combat_policy import (
    _estimate_card_block,
    _estimate_card_damage,
    _live_monsters,
    _monster_attack_damage,
    _passive_end_of_turn_block,
    _power_amount,
    _total_incoming_damage,
)
from rl.schema import VOCAB_SIZE, entity_id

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


LEGACY_COMBAT_GLOBAL_DIM = 36
LEGACY_HAND_ITEM_DIM = 12
LEGACY_MONSTER_ITEM_DIM = 14
COMBAT_GLOBAL_DIM = 56
HAND_ITEM_DIM = 14
MONSTER_ITEM_DIM = 18
COMBAT_CAND_DIM = 16
NUM_COMBAT_KINDS = 4  # 0=play_card, 1=use_potion, 2=end_turn, 3=select


def _clip(val, lo=-10.0, hi=10.0):
    return float(max(lo, min(hi, val)))


def expand_live_combat_actions(state, actions):
    """Expand CommunicationMod `actions` (with `target_indices`) into flat per-target candidates."""
    flat = []
    hand = (state.get("combat") or {}).get("hand") or []
    potions = state.get("potions") or []
    for a in actions:
        kind = a.get("action")
        if kind == "play_card":
            idx = a.get("index")
            cid = hand[idx].get("id", "?") if isinstance(idx, int) and 0 <= idx < len(hand) else "?"
            targets = a.get("target_indices")
            if targets:
                for tgt in targets:
                    flat.append({"action": "play_card", "index": idx, "target": tgt, "token": f"card:{cid}"})
            else:
                entry = {"action": "play_card", "index": idx, "token": f"card:{cid}"}
                if a.get("target") is not None:
                    entry["target"] = a["target"]
                flat.append(entry)
        elif kind == "use_potion":
            idx = a.get("index")
            pid = potions[idx].get("id", "?") if isinstance(idx, int) and 0 <= idx < len(potions) else "?"
            if pid == "FairyPotion":
                continue
            targets = a.get("target_indices")
            if targets:
                for tgt in targets:
                    flat.append({"action": "use_potion", "index": idx, "target": tgt, "token": f"potion:{pid}"})
            else:
                entry = {"action": "use_potion", "index": idx, "token": f"potion:{pid}"}
                if a.get("target") is not None:
                    entry["target"] = a["target"]
                flat.append(entry)
        elif kind == "end_turn":
            flat.append({"action": "end_turn", "token": "end_turn"})
        elif kind in {"choose", "select"}:
            flat.append({"action": kind, "index": a.get("index"), "token": f"select:{a.get('index', 0)}"})
    return flat


def encode_combat_state(combat_or_state, flat_actions):
    """Encode either a live CommunicationMod `state` or a C++ `BattleSession.snapshot()`."""
    if "combat" in combat_or_state and isinstance(combat_or_state["combat"], dict):
        combat = combat_or_state["combat"]
        potions = combat_or_state.get("potions") or []
        floor = int(combat_or_state.get("floor", 1))
        act = int(combat_or_state.get("act", 1 if floor <= 17 else 2 if floor <= 34 else 3 if floor <= 51 else 4))
        is_boss = combat_or_state.get("room_type") == "MonsterRoomBoss" or floor in {16, 33, 50, 51, 56}
        char = combat_or_state.get("class") or combat.get("class") or "IRONCLAD"
    else:
        combat = combat_or_state
        potions = combat.get("potions") or []
        floor = int(combat.get("floor", 1))
        act = 1 if floor <= 17 else 2 if floor <= 34 else 3 if floor <= 51 else 4
        is_boss = bool(combat.get("is_boss")) or floor in {16, 33, 50, 51, 56}
        char = combat.get("class") or "IRONCLAD"

    player = combat.get("player") or {}
    hand = combat.get("hand") or []
    monsters_raw = combat.get("monsters") or []
    live_monsters = _live_monsters(combat)
    piles = combat.get("pile_sizes") or {}

    cur_hp = float(player.get("current_hp", 50))
    max_hp = float(max(1, player.get("max_hp", 80)))
    cur_blk = float(player.get("block", 0))
    energy = float(player.get("energy", 0))
    ept = float(max(1, player.get("energy_per_turn", 3)))
    turn = float(combat.get("turn", 1))
    incoming = float(_total_incoming_damage(combat))
    passive_blk = float(_passive_end_of_turn_block(combat))
    deficit = max(0.0, incoming - cur_blk - passive_blk)
    is_heart = float(any(str(m.get("id") or "") == "CorruptHeart" for _, m in live_monsters))
    has_corruption = float(_power_amount(player, "Corruption") > 0)
    has_barricade = float(_power_amount(player, "Barricade") > 0 or _power_amount(player, "Blur") > 0)
    num_potions = sum(1 for p in potions if p.get("id") not in {None, "", "Potion Slot"})

    stance = str(player.get("stance") or "").casefold()
    orbs = player.get("orbs") or ()
    orb_slots = float(len(orbs)) if orbs else float(player.get("max_orbs", 0))
    n_lightning = sum(1 for o in orbs if str(o.get("id", "")).casefold() == "lightning")
    n_frost = sum(1 for o in orbs if str(o.get("id", "")).casefold() == "frost")
    n_dark = sum(1 for o in orbs if str(o.get("id", "")).casefold() == "dark")
    n_plasma = sum(1 for o in orbs if str(o.get("id", "")).casefold() == "plasma")
    silent_setup = (
        _power_amount(player, "After Image")
        + _power_amount(player, "Accuracy")
        + _power_amount(player, "Noxious Fumes")
        + _power_amount(player, "Envenom")
        + _power_amount(player, "Well Laid Plans")
    )
    silent_burst = _power_amount(player, "Burst") + _power_amount(player, "Phantasmal", "Double Damage")

    glob = [
        floor / 56.0,
        act / 4.0,
        min(turn, 20.0) / 12.0,
        cur_hp / max_hp,
        min(cur_hp, 150.0) / 100.0,
        min(cur_blk, 150.0) / 50.0,
        min(energy, 10.0) / 5.0,
        min(ept, 6.0) / 5.0,
        min(float(player.get("cards_played_this_turn", 0)), 15.0) / 10.0,
        min(incoming, 150.0) / 60.0,
        min(deficit, 150.0) / 60.0,
        1.0 if deficit >= cur_hp else 0.0,
        len(hand) / 10.0,
        min(float(piles.get("draw_pile", 0)), 40.0) / 30.0,
        min(float(piles.get("discard_pile", 0)), 40.0) / 30.0,
        min(float(piles.get("exhaust_pile", 0)), 40.0) / 25.0,
        len(live_monsters) / 5.0,
        1.0 if is_boss else 0.0,
        is_heart,
        num_potions / 4.0,
        _clip(_power_amount(player, "Strength") / 10.0, -2.0, 4.0),
        _clip(_power_amount(player, "Dexterity") / 10.0, -2.0, 4.0),
        min(float(_power_amount(player, "Vulnerable")), 6.0) / 5.0,
        min(float(_power_amount(player, "Weakened", "Weak")), 6.0) / 5.0,
        min(float(_power_amount(player, "Frail")), 6.0) / 5.0,
        min(float(_power_amount(player, "Artifact")), 5.0) / 3.0,
        1.0 if _power_amount(player, "Intangible", "IntangiblePlayer") > 0 else 0.0,
        has_corruption,
        has_barricade,
        min(float(_power_amount(player, "Feel No Pain")), 12.0) / 8.0,
        min(float(_power_amount(player, "Dark Embrace")), 3.0) / 2.0,
        min(float(_power_amount(player, "Demon Form")), 6.0) / 4.0,
        min(float(_power_amount(player, "Metallicize", "Plated Armor")), 15.0) / 10.0,
        1.0 if _power_amount(player, "Evolve") > 0 else 0.0,
        1.0 if _power_amount(player, "Double Tap") > 0 else 0.0,
        1.0 if _power_amount(player, "No Draw") > 0 else 0.0,
        # 4-character extensions (indices 36..55; legacy 36-dim checkpoints cleanly slice [:36])
        *(1.0 if char == c else 0.0 for c in CHARACTER_ORDER),
        1.0 if stance == "wrath" else 0.0,
        1.0 if stance == "calm" else 0.0,
        1.0 if stance == "divinity" else 0.0,
        1.0 if stance not in {"wrath", "calm", "divinity"} else 0.0,
        min(float(_power_amount(player, "Mantra")), 10.0) / 10.0,
        min(float(_power_amount(player, "MentalFortress", "Controlled")), 20.0) / 10.0,
        min(float(_power_amount(player, "Adaptation")), 6.0) / 4.0,
        min(float(_power_amount(player, "LikeWater")), 20.0) / 10.0,
        _clip(_power_amount(player, "Focus") / 6.0, -2.0, 3.0),
        min(orb_slots, 10.0) / 10.0,
        min(float(n_lightning), 5.0) / 5.0,
        min(float(n_frost), 5.0) / 5.0,
        min(float(n_dark), 5.0) / 5.0,
        min(float(n_plasma), 5.0) / 5.0,
        min(float(silent_setup), 20.0) / 10.0,
        min(float(silent_burst), 3.0) / 3.0,
    ]

    # Hand entities
    hand_ids = []
    hand_feats = []
    for c in hand[:10]:
        cid = canonical_card_base(c.get("id", "unknown"))
        ctype = str(c.get("type") or "")
        cost = max(0, int(c.get("cost", 1)))
        if c.get("free_to_play_once") or (has_corruption and ctype == "SKILL"):
            cost = 0
        est_dmg = _estimate_card_damage(c, player, live_monsters[0][1] if live_monsters else None)
        est_blk = _estimate_card_block(c, player)
        hand_ids.append(entity_id(f"card:{cid}"))
        hand_feats.append([
            min(cost, 5) / 4.0,
            1.0 if c.get("upgrades", 0) else 0.0,
            1.0 if c.get("is_playable") else 0.0,
            1.0 if c.get("has_target") else 0.0,
            1.0 if c.get("exhausts") else 0.0,
            1.0 if ctype == "ATTACK" else 0.0,
            1.0 if ctype == "SKILL" else 0.0,
            1.0 if ctype == "POWER" else 0.0,
            1.0 if ctype in {"STATUS", "CURSE"} else 0.0,
            min(est_dmg, 80.0) / 30.0,
            min(est_blk, 80.0) / 30.0,
            1.0 if cost == 0 else 0.0,
            1.0 if (c.get("retains") or c.get("self_retain")) else 0.0,
            1.0 if c.get("ethereal") else 0.0,
        ])
    if not hand_ids:
        hand_ids = [0]
        hand_feats = [[0.0] * HAND_ITEM_DIM]

    # Live monster entities
    mon_ids = []
    mon_feats = []
    for _, m in live_monsters[:5]:
        mid = str(m.get("id") or "unknown")
        mhp = float(max(0, m.get("current_hp", 0)))
        mmax = float(max(1, m.get("max_hp", 1)))
        mblk = float(max(0, m.get("block", 0)))
        mdmg = float(_monster_attack_damage(m))
        mhits = float(max(0, int(m.get("move_hits", 0))))
        mon_ids.append(entity_id(f"monster:{mid}"))
        mon_feats.append([
            mhp / mmax,
            min(mhp, 800.0) / 200.0,
            min(mblk, 100.0) / 40.0,
            1.0 if mdmg > 0 else 0.0,
            min(mdmg, 120.0) / 50.0,
            min(mhits, 15.0) / 5.0,
            _clip(_power_amount(m, "Strength") / 10.0, -2.0, 4.0),
            min(float(_power_amount(m, "Vulnerable")), 6.0) / 5.0,
            min(float(_power_amount(m, "Weak")), 6.0) / 5.0,
            min(float(_power_amount(m, "Artifact")), 5.0) / 3.0,
            min(float(_power_amount(m, "Thorns")), 10.0) / 5.0,
            min(float(_power_amount(m, "BeatOfDeath", "Beat of Death")), 5.0) / 3.0,
            min(float(_power_amount(m, "Invincible")), 300.0) / 200.0,
            1.0 if m.get("targetable", True) else 0.0,
            min(float(_power_amount(m, "Poison")), 60.0) / 30.0,
            min(float(_power_amount(m, "Lockon", "Lock-On")), 5.0) / 5.0,
            min(float(_power_amount(m, "BlockReturnPower", "BlockReturn")), 10.0) / 5.0,
            1.0 if _power_amount(m, "CorpseExplosionPower", "CorpseExplosion") > 0 else 0.0,
        ])
    if not mon_ids:
        mon_ids = [0]
        mon_feats = [[0.0] * MONSTER_ITEM_DIM]

    # Candidate actions
    cand_ent_ids = []
    cand_kind_ids = []
    cand_mon_ids = []
    cand_feats = []
    for act_opt in flat_actions:
        kind = act_opt.get("action")
        tgt = act_opt.get("target")
        target_m = monsters_raw[tgt] if isinstance(tgt, int) and 0 <= tgt < len(monsters_raw) else (live_monsters[0][1] if live_monsters else None)
        mon_ent = entity_id(f"monster:{target_m.get('id') or 'unknown'}") if (tgt is not None and target_m is not None) else 0
        t_hp_ratio = float(target_m.get("current_hp", 0)) / float(max(1, target_m.get("max_hp", 1))) if target_m else 0.0
        t_inc = float(_monster_attack_damage(target_m)) if target_m else 0.0
        t_ehp = float(target_m.get("current_hp", 1)) + float(target_m.get("block", 0)) if target_m else 999.0
        t_vuln = 1.0 if (target_m and _power_amount(target_m, "Vulnerable") > 0) else 0.0
        t_weak = 1.0 if (target_m and _power_amount(target_m, "Weak") > 0) else 0.0

        if kind == "play_card":
            idx = act_opt.get("index", 0)
            card = hand[idx] if isinstance(idx, int) and 0 <= idx < len(hand) else {}
            cid = card.get("id", "unknown")
            ctype = str(card.get("type") or "")
            cost = max(0, int(card.get("cost", 1)))
            if card.get("free_to_play_once") or (has_corruption and ctype == "SKILL"):
                cost = 0
            est_dmg = _estimate_card_damage(card, player, target_m)
            est_blk = _estimate_card_block(card, player)
            useful_blk = min(est_blk, deficit)
            kills_target = 1.0 if (est_dmg >= t_ehp and target_m is not None) else 0.0
            kills_fight = 1.0 if (kills_target > 0 and len(live_monsters) == 1) else 0.0
            cand_ent_ids.append(entity_id(f"card:{cid}"))
            cand_kind_ids.append(0)
            cand_mon_ids.append(mon_ent)
            cand_feats.append([
                min(cost, 5) / 4.0,
                1.0 if card.get("upgrades", 0) else 0.0,
                min(est_dmg, 80.0) / 30.0,
                min(est_blk, 80.0) / 30.0,
                kills_target,
                kills_fight,
                min(useful_blk, 60.0) / 30.0,
                t_hp_ratio,
                min(t_inc, 120.0) / 50.0,
                t_vuln,
                t_weak,
                1.0 if ctype == "POWER" else 0.0,
                1.0 if ctype == "ATTACK" else 0.0,
                1.0 if ctype == "SKILL" else 0.0,
                0.0,
                1.0 if card.get("exhausts") else 0.0,
            ])
        elif kind == "use_potion":
            idx = act_opt.get("index", 0)
            pot = potions[idx] if isinstance(idx, int) and 0 <= idx < len(potions) else {}
            pid = pot.get("id", "unknown")
            cand_ent_ids.append(entity_id(f"potion:{pid}"))
            cand_kind_ids.append(1)
            cand_mon_ids.append(mon_ent)
            cand_feats.append([
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                t_hp_ratio, min(t_inc, 120.0) / 50.0, t_vuln, t_weak,
                0.0, 0.0, 0.0, 0.0, 1.0 if (is_boss or is_heart) else 0.0,
            ])
        elif kind == "end_turn":
            cand_ent_ids.append(entity_id("special:end_turn"))
            cand_kind_ids.append(2)
            cand_mon_ids.append(0)
            cand_feats.append([
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                1.0 if energy == 0 else 0.0,
            ])
        else:
            cand_ent_ids.append(entity_id(f"special:sel:{act_opt.get('index', 0)}"))
            cand_kind_ids.append(3)
            cand_mon_ids.append(0)
            cand_feats.append([0.0] * COMBAT_CAND_DIM)

    return {
        "global": glob,
        "hand_ids": hand_ids,
        "hand_feats": hand_feats,
        "mon_ids": mon_ids,
        "mon_feats": mon_feats,
        "cand_ent_ids": cand_ent_ids,
        "cand_kind_ids": cand_kind_ids,
        "cand_mon_ids": cand_mon_ids,
        "cand_feats": cand_feats,
    }


def collate_combat_batch(encoded_list, device="cpu"):
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for CombatNet.")
    bsz = len(encoded_list)
    max_hand = max(len(e["hand_ids"]) for e in encoded_list)
    max_mon = max(len(e["mon_ids"]) for e in encoded_list)
    max_cand = max(len(e["cand_ent_ids"]) for e in encoded_list)

    glob = torch.tensor([e["global"] for e in encoded_list], dtype=torch.float32, device=device)
    hand_ids = torch.zeros((bsz, max_hand), dtype=torch.long, device=device)
    hand_feats = torch.zeros((bsz, max_hand, HAND_ITEM_DIM), dtype=torch.float32, device=device)
    hand_mask = torch.zeros((bsz, max_hand), dtype=torch.bool, device=device)

    mon_ids = torch.zeros((bsz, max_mon), dtype=torch.long, device=device)
    mon_feats = torch.zeros((bsz, max_mon, MONSTER_ITEM_DIM), dtype=torch.float32, device=device)
    mon_mask = torch.zeros((bsz, max_mon), dtype=torch.bool, device=device)

    cand_ent = torch.zeros((bsz, max_cand), dtype=torch.long, device=device)
    cand_kind = torch.zeros((bsz, max_cand), dtype=torch.long, device=device)
    cand_mon = torch.zeros((bsz, max_cand), dtype=torch.long, device=device)
    cand_feats = torch.zeros((bsz, max_cand, COMBAT_CAND_DIM), dtype=torch.float32, device=device)
    cand_mask = torch.zeros((bsz, max_cand), dtype=torch.bool, device=device)

    for i, e in enumerate(encoded_list):
        nh = len(e["hand_ids"])
        hand_ids[i, :nh] = torch.tensor(e["hand_ids"], dtype=torch.long, device=device)
        hand_feats[i, :nh] = torch.tensor(e["hand_feats"], dtype=torch.float32, device=device)
        hand_mask[i, :nh] = hand_ids[i, :nh] != 0

        nm = len(e["mon_ids"])
        mon_ids[i, :nm] = torch.tensor(e["mon_ids"], dtype=torch.long, device=device)
        mon_feats[i, :nm] = torch.tensor(e["mon_feats"], dtype=torch.float32, device=device)
        mon_mask[i, :nm] = mon_ids[i, :nm] != 0

        nc = len(e["cand_ent_ids"])
        cand_ent[i, :nc] = torch.tensor(e["cand_ent_ids"], dtype=torch.long, device=device)
        cand_kind[i, :nc] = torch.tensor(e["cand_kind_ids"], dtype=torch.long, device=device)
        cand_mon[i, :nc] = torch.tensor(e["cand_mon_ids"], dtype=torch.long, device=device)
        cand_feats[i, :nc] = torch.tensor(e["cand_feats"], dtype=torch.float32, device=device)
        cand_mask[i, :nc] = True

    return {
        "global": glob,
        "hand_ids": hand_ids,
        "hand_feats": hand_feats,
        "hand_mask": hand_mask,
        "mon_ids": mon_ids,
        "mon_feats": mon_feats,
        "mon_mask": mon_mask,
        "cand_ent": cand_ent,
        "cand_kind": cand_kind,
        "cand_mon": cand_mon,
        "cand_feats": cand_feats,
        "cand_mask": cand_mask,
    }


if TORCH_AVAILABLE:
    from rl.model import AttentionPool

    class CombatNet(nn.Module):
        """Fast Entity-Attention Candidate Scorer + Value Network for solver-free in-combat play."""

        def __init__(self, d_model=128, emb_dim=32, global_dim=COMBAT_GLOBAL_DIM, hand_dim=HAND_ITEM_DIM, mon_dim=MONSTER_ITEM_DIM):
            super().__init__()
            self.global_dim = int(global_dim)
            self.hand_dim = int(hand_dim)
            self.mon_dim = int(mon_dim)
            self.config = {
                "d_model": d_model,
                "emb_dim": emb_dim,
                "global_dim": self.global_dim,
                "hand_dim": self.hand_dim,
                "mon_dim": self.mon_dim,
            }
            self.entity_emb = nn.Embedding(VOCAB_SIZE, emb_dim, padding_idx=0)
            self.kind_emb = nn.Embedding(NUM_COMBAT_KINDS, 16)

            self.hand_proj = nn.Sequential(
                nn.Linear(emb_dim + self.hand_dim, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.SiLU(),
            )
            self.hand_pool = AttentionPool(d_model // 2)

            self.mon_proj = nn.Sequential(
                nn.Linear(emb_dim + self.mon_dim, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.SiLU(),
            )
            self.mon_pool = AttentionPool(d_model // 2)

            trunk_in = self.global_dim + (d_model // 2) + (d_model // 2)
            self.state_trunk = nn.Sequential(
                nn.Linear(trunk_in, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            self.value_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.SiLU(),
                nn.Linear(d_model // 2, 1),
            )

            cand_in = emb_dim + emb_dim + 16 + COMBAT_CAND_DIM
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

        def forward(self, batch):
            bsz, max_cand = batch["cand_ent"].shape
            h_e = self.entity_emb(batch["hand_ids"])
            h_f = batch["hand_feats"][..., :self.hand_dim]
            h_h = self.hand_proj(torch.cat([h_e, h_f], dim=-1))
            hand_vec = self.hand_pool(h_h, batch["hand_mask"])

            m_e = self.entity_emb(batch["mon_ids"])
            m_f = batch["mon_feats"][..., :self.mon_dim]
            m_h = self.mon_proj(torch.cat([m_e, m_f], dim=-1))
            mon_vec = self.mon_pool(m_h, batch["mon_mask"])

            glob = batch["global"][..., :self.global_dim]
            state_emb = self.state_trunk(torch.cat([glob, hand_vec, mon_vec], dim=-1))
            values = self.value_head(state_emb).squeeze(-1)

            c_ent = self.entity_emb(batch["cand_ent"])
            c_mon = self.entity_emb(batch["cand_mon"])
            c_kind = self.kind_emb(batch["cand_kind"])
            c_h = self.cand_proj(torch.cat([c_ent, c_mon, c_kind, batch["cand_feats"]], dim=-1))

            s_exp = state_emb.unsqueeze(1).expand(bsz, max_cand, -1)
            logits = self.scorer(torch.cat([s_exp, c_h, s_exp * c_h], dim=-1)).squeeze(-1)
            logits = logits.masked_fill(~batch["cand_mask"], -1e9)
            return logits, values

        @torch.no_grad()
        def select_action(self, encoded, deterministic=True, temperature=1.0, device="cpu"):
            batch = collate_combat_batch([encoded], device=device)
            logits, value = self.forward(batch)
            n = len(encoded["cand_ent_ids"])
            cand_logits = logits[0, :n] / max(1e-4, temperature)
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
            cfg.setdefault("global_dim", LEGACY_COMBAT_GLOBAL_DIM)
            cfg.setdefault("hand_dim", LEGACY_HAND_ITEM_DIM)
            cfg.setdefault("mon_dim", LEGACY_MONSTER_ITEM_DIM)
            model = cls(**cfg).to(device)
            model.load_state_dict(payload["state_dict"])
            model.eval()
            return model, payload.get("meta", {})
else:
    class CombatNet:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required for CombatNet.")

        @classmethod
        def load_checkpoint(cls, *args, **kwargs):
            raise RuntimeError("PyTorch is required for CombatNet.")


class CombatRLPolicy:
    """Loaded neural CombatNet wrapper for live CommunicationMod and solver-free simulation."""

    def __init__(self, model, device="cpu", meta=None):
        self.model = model
        self.device = device
        self.meta = meta or {}

    def choose(self, state, actions, deterministic=True):
        # Only control Ironclad (or unspecified character) when trained on Ironclad.
        trained_char = self.meta.get("character")
        if trained_char and state.get("class") and state["class"] != trained_char:
            return None
        flat = expand_live_combat_actions(state, actions)
        if not flat:
            return None
        if len(flat) == 1:
            return flat[0]
        encoded = encode_combat_state(state, flat)
        idx, _, _ = self.model.select_action(encoded, deterministic=deterministic, device=self.device)
        if 0 <= idx < len(flat):
            return flat[idx]
        return flat[0]


def load_combat_policy(path, device="cpu"):
    if path is None:
        return None
    model, meta = CombatNet.load_checkpoint(path, device=device)
    return CombatRLPolicy(model, device=device, meta=meta)
