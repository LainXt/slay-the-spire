"""Pure-Python AlphaDefect-style entity & computed-consequence encoder for out-of-combat states."""

from collections import Counter

from canonical_ids import CHARACTER_ORDER, STARTER_RELICS, canonical_card_base, canonical_relic_id
from local_policy import fallback_score, heart_prior
from rl.schema import (
    ACTION_KIND_VOCAB, CAND_DIM, DECK_ITEM_DIM, GLOBAL_DIM, MAX_DECK_ITEMS, MAX_RELICS,
    boss_id, canonical_event_token, entity_id, screen_id,
)
from run_strategy import (
    ORB_GENERATORS, ROLE_CARDS, SCRY_CARDS, base_energy, deck_cards_list, deck_counts,
    has_discard_engine, has_exhaust_engine, has_orb_focus, has_poison_engine,
    has_shiv_engine, has_stance_engine, has_strength_scaling, relic_ids, role_counts,
)

ROLE_ORDER = ("damage", "block", "area", "scaling", "draw", "energy", "status_clear")


def _clip(value, low=-1.0, high=1.0):
    return max(low, min(high, float(value)))


def _recent_hp_loss(state):
    history = state.get("decision", {}).get("context", {}).get("combat_history") or ()
    losses = [e["hp_loss"] for e in history[-5:] if isinstance(e.get("hp_loss"), (int, float))]
    return (sum(losses) / len(losses)) if losses else 0.0


def _role_needs(state, counts):
    act = state.get("act", 1)
    floor = state.get("floor", 0)
    early = act == 1 and floor <= 7
    energy = base_energy(state)
    return {
        "damage": float((early and counts["damage"] < 2) or counts["damage"] < 3),
        "block": float((act >= 2 and counts["block"] < 4) or counts["block"] < 2),
        "area": float(counts["area"] == 0),
        "scaling": float(not early and counts["scaling"] < 2),
        "draw": float(not early and counts["draw"] < 2),
        "energy": float(not early and energy == 3 and counts["energy"] == 0),
        "status_clear": float(act >= 2 and counts["status_clear"] == 0),
    }


def _encode_global(state, deck_counter, relics, counts):
    max_hp = max(1, state.get("max_hp", 75))
    hp = state.get("current_hp", max_hp)
    size = max(1, sum(deck_counter.values()))
    strikes = sum(v for k, v in deck_counter.items() if k.startswith("Strike_"))
    defends = sum(v for k, v in deck_counter.items() if k.startswith("Defend_"))
    curses = sum(
        c.get("copies", 1) for c in deck_cards_list(state)
        if c.get("type") == "CURSE" or c.get("id") == "AscendersBane"
    )
    potions = state.get("potions", ())
    empty_slots = sum(1 for p in potions if isinstance(p, dict) and p.get("id") == "Potion Slot")
    filled_potions = sum(1 for p in potions if isinstance(p, dict) and p.get("id") not in {None, "Potion Slot"})
    keys = state.get("keys") or {}
    act = state.get("act", 1)
    floor = state.get("floor", 0)

    char = state.get("class")
    starter_relic = STARTER_RELICS.get(char)
    orb_gen_cnt = sum(deck_counter.get(c, 0) for c in ORB_GENERATORS)
    scry_cnt = sum(deck_counter.get(c, 0) for c in SCRY_CARDS)

    vec = [
        _clip(floor / 56.0, 0.0, 1.2),
        _clip(act / 4.0, 0.0, 1.0),
        _clip(state.get("ascension_level", 0) / 20.0, 0.0, 1.0),
        _clip(hp / max_hp, 0.0, 1.0),
        _clip(max_hp / 100.0, 0.0, 1.5),
        _clip(state.get("gold", 0) / 500.0, 0.0, 2.0),
        _clip(base_energy(state) / 5.0, 0.0, 1.5),
        _clip(filled_potions / 4.0, 0.0, 1.0),
        _clip(empty_slots / 4.0, 0.0, 1.0),
        1.0 if keys.get("emerald") else 0.0,
        1.0 if keys.get("ruby") else 0.0,
        1.0 if keys.get("sapphire") else 0.0,
        _clip(size / 35.0, 0.0, 2.0),
        _clip(strikes / size, 0.0, 1.0),
        _clip(defends / size, 0.0, 1.0),
        _clip(curses / 5.0, 0.0, 1.0),
        # 7 role densities
        *(_clip(counts[r] / 8.0, 0.0, 1.5) for r in ROLE_ORDER),
        # Engine-computed synergy/state flags (indices 23..35 kept identical for legacy 36-dim Ironclad checkpoints!)
        1.0 if has_exhaust_engine(deck_counter, relics) else 0.0,
        1.0 if has_strength_scaling(deck_counter, relics) else 0.0,
        1.0 if "Snecko Eye" in relics else 0.0,
        1.0 if "Runic Pyramid" in relics else 0.0,
        1.0 if deck_counter.get("Corruption", 0) > 0 else 0.0,
        1.0 if "Dead Branch" in relics else 0.0,
        1.0 if "Coffee Dripper" in relics else 0.0,
        1.0 if "Fusion Hammer" in relics else 0.0,
        1.0 if "Mark of the Bloom" in relics else 0.0,
        1.0 if "Burning Blood" in relics or "Black Blood" in relics else 0.0,
        _clip(_recent_hp_loss(state) / 35.0, 0.0, 1.5),
        _clip(screen_id(state.get("screen_type")) / 12.0, 0.0, 1.0),
        _clip(boss_id(state.get("act_boss")) / 12.0, 0.0, 1.0),
        # 4-character extensions (indices 36..47)
        *(1.0 if char == c else 0.0 for c in CHARACTER_ORDER),
        1.0 if has_poison_engine(deck_counter, relics) else 0.0,
        1.0 if has_shiv_engine(deck_counter, relics) else 0.0,
        1.0 if has_discard_engine(deck_counter, relics) else 0.0,
        1.0 if has_orb_focus(deck_counter, relics) else 0.0,
        _clip(orb_gen_cnt / 6.0, 0.0, 1.5),
        1.0 if has_stance_engine(deck_counter, relics) else 0.0,
        _clip(scry_cnt / 4.0, 0.0, 1.5),
        1.0 if (starter_relic and starter_relic in relics) else 0.0,
    ]
    assert len(vec) == GLOBAL_DIM, len(vec)
    return vec


def _encode_deck(state):
    cards = deck_cards_list(state)
    if not cards:
        counts = deck_counts(state)
        cards = [{"id": cid, "copies": cnt, "upgrades": 0} for cid, cnt in sorted(counts.items())]
    ids = []
    feats = []
    for card in cards[:MAX_DECK_ITEMS]:
        cid = canonical_card_base(card.get("id", ""))
        ids.append(entity_id(cid))
        cost = card.get("cost", 1)
        cost_val = _clip((cost if isinstance(cost, int) and cost >= 0 else 1) / 3.0, 0.0, 1.5)
        ctype = card.get("type", "")
        row = [
            _clip(card.get("copies", 1) / 5.0, 0.0, 1.5),
            1.0 if card.get("upgrades", 0) > 0 else 0.0,
            cost_val,
            1.0 if ctype == "ATTACK" else 0.0,
            1.0 if ctype == "SKILL" else 0.0,
            1.0 if ctype == "POWER" else 0.0,
            1.0 if ctype in {"CURSE", "STATUS"} else 0.0,
            1.0 if cid in ROLE_CARDS["damage"] else 0.0,
            1.0 if cid in ROLE_CARDS["block"] else 0.0,
            1.0 if cid in ROLE_CARDS["area"] else 0.0,
            1.0 if cid in ROLE_CARDS["scaling"] else 0.0,
            1.0 if cid in ROLE_CARDS["draw"] else 0.0,
        ]
        assert len(row) == DECK_ITEM_DIM
        feats.append(row)
    if not ids:
        ids = [0]
        feats = [[0.0] * DECK_ITEM_DIM]
    return ids, feats


def _encode_relics(relics):
    ids = [entity_id(canonical_relic_id(r)) for r in sorted(relics)[:MAX_RELICS]]
    return ids or [0]


def _classify_and_encode_candidate(state, option, deck_counter, needs, prior_score, heart_val):
    screen = state.get("screen_type", "NONE")
    ss = state.get("screen_state") or {}
    cmd = option.get("action", "")
    token = option.get("token", cmd)
    idx = option.get("index")
    gold = max(1.0, float(state.get("gold", 0)))

    kind = "other"
    ent = token
    card = None
    price = 0.0
    room_stats = [0.0] * 7  # M, E, R, $, ?, burning_flag, burning_inv_dist

    if screen == "MAP":
        if token == "boss":
            kind = "boss"
            ent = state.get("act_boss") or "boss"
        else:
            kind = "room"
            ent = token
            branches = state.get("decision", {}).get("context", {}).get("branches") or ()
            branch = next((b for b in branches if b.get("index") == idx), None)
            if branch:
                paths = branch.get("paths") or ()
                if paths:
                    # Aggregate best-case room counts across reachable paths.
                    room_stats[0] = _clip(max(p.count("M") for p in paths) / 6.0, 0.0, 1.0)
                    room_stats[1] = _clip(max(p.count("E") for p in paths) / 4.0, 0.0, 1.0)
                    room_stats[2] = _clip(max(p.count("R") for p in paths) / 4.0, 0.0, 1.0)
                    room_stats[3] = _clip(max(p.count("$") for p in paths) / 3.0, 0.0, 1.0)
                    room_stats[4] = _clip(max(p.count("?") for p in paths) / 5.0, 0.0, 1.0)
                b_dist = (branch.get("nearest_rooms") or {}).get("burning_elite")
                if b_dist:
                    room_stats[5] = 1.0
                    room_stats[6] = 1.0 / max(1, b_dist)
    elif screen == "CARD_REWARD":
        if token == "skip":
            kind = "skip"
            ent = "skip"
        elif token == "choose:bowl":
            kind = "bowl"
            ent = "Singing Bowl"
        elif token.startswith("card:") and idx is not None and idx < len(ss.get("cards", ())):
            kind = "card"
            card = ss["cards"][idx]
            ent = card.get("id", token)
    elif screen == "SHOP_SCREEN":
        if cmd in {"leave", "return", "cancel"}:
            kind = "leave"
            ent = "leave"
        elif token == "choose:purge":
            kind = "purge"
            ent = "purge"
            price = float(ss.get("purge_cost", 75))
        elif cmd == "choose":
            name = token.removeprefix("choose:")
            for group, k_name in (("cards", "shop_card"), ("relics", "shop_relic"), ("potions", "shop_potion")):
                match = next((it for it in ss.get(group, ()) if str(it.get("name", "")).casefold() == name), None)
                if match is not None:
                    kind = k_name
                    ent = match.get("id", name)
                    price = float(match.get("price", 0))
                    if group == "cards":
                        card = match
                    break
    elif screen == "REST":
        sub = token.removeprefix("choose:")
        kind = sub if sub in ACTION_KIND_VOCAB else "other"
        ent = token
    elif screen == "BOSS_REWARD":
        if cmd == "choose" and idx is not None and idx < len(ss.get("relics", ())):
            kind = "boss_relic"
            ent = ss["relics"][idx].get("id", token)
        elif cmd in {"skip", "proceed", "leave"}:
            kind = "skip"
            ent = "skip"
    elif screen == "GRID":
        if cmd in {"confirm", "proceed"}:
            kind = "confirm"
            ent = cmd
        elif cmd == "choose" and idx is not None and idx < len(ss.get("cards", ())):
            kind = "grid_card"
            card = ss["cards"][idx]
            ent = card.get("id", token)
    elif screen == "EVENT":
        kind = "event_choice" if cmd == "choose" else (cmd if cmd in ACTION_KIND_VOCAB else "other")
        event_id = ss.get("event_id") or ss.get("event_name") or ""
        lbl = token.partition(":")[2].strip() if ":" in token else token
        opt_text = ""
        if idx is not None:
            opt_text = next(
                (o.get("text", "") for o in ss.get("options", ()) if o.get("choice_index") == idx and not o.get("disabled")),
                "",
            )
        ent = canonical_event_token(event_id, lbl, opt_text)
    else:
        kind = cmd if cmd in ACTION_KIND_VOCAB else "other"

    has_prior = 1.0 if prior_score is not None else 0.0
    scaled_prior = _clip((prior_score / 5.0) if prior_score is not None else 0.0, -2.0, 2.0)

    # Card-specific computed consequence features
    card_cost = 0.0
    card_upg = 0.0
    card_dups = 0.0
    role_flags = [0.0] * 5  # damage, block, area, scaling, draw
    fills_gap = 0.0
    if card is not None:
        cid = card.get("id", "")
        c_cost = card.get("cost", 1)
        card_cost = _clip((c_cost if isinstance(c_cost, int) and c_cost >= 0 else 1) / 3.0, 0.0, 1.5)
        card_upg = 1.0 if card.get("upgrades", 0) > 0 else 0.0
        card_dups = _clip(deck_counter.get(cid, 0) / 4.0, 0.0, 1.5)
        for i, role in enumerate(("damage", "block", "area", "scaling", "draw")):
            if cid in ROLE_CARDS[role]:
                role_flags[i] = 1.0
                if needs[role] > 0:
                    fills_gap += 0.35
        fills_gap = _clip(fills_gap, 0.0, 1.0)

    feats = [
        has_prior,
        scaled_prior,
        _clip(heart_val, -1.5, 1.5),
        1.0 if kind in {"skip", "leave"} else 0.0,
        _clip(price / 300.0, 0.0, 2.0),
        _clip((gold - price) / 300.0, -1.0, 2.0) if price > 0 else 0.0,
        card_cost,
        card_upg,
        card_dups,
        *role_flags,
        fills_gap,
        1.0 if ss.get("for_upgrade") else 0.0,
        1.0 if (ss.get("for_purge") or ss.get("for_transform")) else 0.0,
        *room_stats,
    ]
    assert len(feats) == CAND_DIM, len(feats)
    return entity_id(ent), ACTION_KIND_VOCAB[kind], feats


def encode_decision(state, options, heart_model=None):
    """Encode an out-of-combat state and its legal candidate options into structured numeric arrays."""
    deck_counter = deck_counts(state)
    relics = relic_ids(state)
    counts = role_counts(deck_counter)
    needs = _role_needs(state, counts)

    global_feats = _encode_global(state, deck_counter, relics, counts)
    deck_ids, deck_feats = _encode_deck(state)
    relic_ent_ids = _encode_relics(relics)
    scr_id = screen_id(state.get("screen_type"))

    heart_scores = (
        heart_prior(state, options, heart_model)
        if heart_model and state.get("screen_type") == "CARD_REWARD"
        else {}
    )
    cand_ent_ids = []
    cand_kind_ids = []
    cand_feats = []
    for option in options:
        prior = fallback_score(state, option)
        ent_id, kind_id, c_feats = _classify_and_encode_candidate(
            state, option, deck_counter, needs, prior, heart_scores.get(option.get("token"), 0.0)
        )
        cand_ent_ids.append(ent_id)
        cand_kind_ids.append(kind_id)
        cand_feats.append(c_feats)

    return {
        "global": global_feats,
        "screen_id": scr_id,
        "deck_ids": deck_ids,
        "deck_feats": deck_feats,
        "relic_ids": relic_ent_ids,
        "cand_ent_ids": cand_ent_ids,
        "cand_kind_ids": cand_kind_ids,
        "cand_feats": cand_feats,
    }
