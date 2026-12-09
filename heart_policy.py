"""Lightweight deck-aware linear choice models for A20 Heart runs (per-character isolated in v3)."""

from collections import Counter
import math

from canonical_ids import canonical_boss_id, canonical_card_base, canonical_relic_id, card_cost_band
from run_strategy import (
    ENERGY_RELICS, EXHAUST_SOURCES, MULTI_HIT_ATTACKS, ROLE_CARDS,
    deck_counts, has_exhaust_engine, has_strength_scaling, relic_ids, role_counts,
)

SILENT_POISON = {"Deadly Poison", "Bouncing Flask", "Noxious Fumes", "Poisoned Stab", "Corpse Explosion", "Crippling Poison", "Envenom", "Catalyst"}
SILENT_SHIV = {"Blade Dance", "Cloak And Dagger", "Infinite Blades", "Storm of Steel", "Accuracy"}
SILENT_DISCARD = {"Acrobatics", "Calculated Gamble", "Prepared", "Dagger Throw", "Tools of the Trade", "Survivor", "Concentrate", "Reflex", "Tactician", "Eviscerate", "Underhanded Strike"}
DEFECT_FOCUS = {"Defragment", "Biased Cognition", "Consume", "Loop", "Capacitor", "DataDisk", "Cables", "Runic Capacitor", "Inserter"}
DEFECT_ORBS = {"Glacier", "Coolheaded", "Chill", "Ball Lightning", "Cold Snap", "Doom and Gloom", "Electrodynamics", "Rainbow", "Darkness", "Tempest", "Chaos"}
WATCHER_STANCE = {"Eruption", "Tantrum", "Vigilance", "FearNoEvil", "InnerPeace", "EmptyFist", "EmptyBody", "EmptyMind", "Meditate", "Indignation", "Crescendo", "ClearTheMind", "Adaptation", "MentalFortress", "FlurryOfBlows"}
WATCHER_SCRY = {"CutThroughFate", "ThirdEye", "Wireheading", "Nirvana", "Weave", "JustLucky"}


def context_from_state(state):
    """Extract pre-choice deck, relic, and canonical boss context from a live state snapshot."""
    deck = deck_counts(state)
    if not deck:
        return None
    return {
        "deck": deck,
        "relics": relic_ids(state),
        "act_boss": canonical_boss_id(state.get("act_boss")),
    }


def task_weights_for(model, task, character=None):
    """Return per-character weights when present (v3), falling back to global weights (v1/v2)."""
    if not model:
        return None
    by_char = model.get("by_character")
    if character and isinstance(by_char, dict):
        char_block = by_char.get(character)
        if isinstance(char_block, dict) and isinstance(char_block.get(task), dict):
            return char_block[task]
    weights = model.get(task)
    return weights if isinstance(weights, dict) else None


def choice_features(task, token, character, floor, hp_ratio=1, deck_context=None):
    stage = "opening" if floor <= 7 else "act1" if floor <= 17 else "act2" if floor <= 34 else "late"
    if task == "camp":
        hp_band = min(4, int(hp_ratio * 5))
        features = {
            token: 1, f"{token}/{character}": 1, f"{token}/{stage}": 1, f"{token}/hp": hp_ratio,
            f"{token}/hp{hp_band}": 1, f"{token}/last": int(floor in {15, 32, 49}),
            f"{token}/act3": int(35 <= floor <= 49), f"{token}/floor": floor / 56,
        }
        if deck_context and deck_context.get("relics"):
            relics = {canonical_relic_id(r) for r in deck_context["relics"]}
            if "Pantograph" in relics and floor in {15, 32, 49}:
                features[f"{token}/pantograph_boss"] = 1
        return features

    raw_deck = deck_context.get("deck") if deck_context else None
    deck = Counter()
    if raw_deck:
        for k, v in raw_deck.items():
            deck[canonical_card_base(k)] += v
    else:
        deck = None
    relics = {canonical_relic_id(r) for r in deck_context.get("relics", ())} if deck_context else set()
    act_boss = canonical_boss_id(deck_context.get("act_boss")) if deck_context else None

    if task == "boss_relics":
        rid = canonical_relic_id(token.removeprefix("relic:"))
        act_tag = "act1" if floor <= 20 else "act2"
        features = {
            f"relic/{rid}": 1,
            f"relic/{rid}/{character}": 1,
            f"relic/{rid}/{act_tag}": 1,
        }
        if rid in ENERGY_RELICS:
            features[f"boss_energy/{character}/{act_tag}"] = 1
            features[f"boss_energy/{act_tag}"] = 1
            if 3 + sum(1 for r in ENERGY_RELICS if r in relics) == 3:
                features[f"boss_energy/{character}/from3"] = 1
                features["boss_energy/from3"] = 1
        if deck:
            basics = sum(copies for cid, copies in deck.items() if cid.startswith(("Strike_", "Defend_")))
            if rid == "Pandora's Box" and basics >= 6:
                features["relic/pandora/high_basics"] = 1
            if (rid == "Runic Pyramid" and "Snecko Eye" in relics) or (rid == "Snecko Eye" and "Runic Pyramid" in relics):
                features["relic/trap/snecko_pyramid"] = 1
            if rid == "Coffee Dripper" and (
                bool(relics & {"Burning Blood", "Black Blood", "Meat on the Bone", "Eternal Feather", "MealTicket"})
                or deck.get("Self Repair", 0) > 0
                or deck.get("Reaper", 0) > 0
                or deck.get("Feed", 0) > 0
            ):
                features["relic/coffee/has_sustain"] = 1
            if rid == "Fusion Hammer" and (deck.get("Apotheosis", 0) > 0 or deck.get("LessonLearned", 0) > 0):
                features["relic/fusion/has_upgrade_source"] = 1
            if rid == "Cursed Key" and "Omamori" in relics:
                features["relic/cursed_key/omamori"] = 1
            if rid == "Velvet Choker" and (
                deck.get("Corruption", 0) > 0
                or "Dead Branch" in relics
                or sum(deck.get(c, 0) for c in ("Blade Dance", "Adrenaline", "Calculated Gamble", "Gash", "FlurryOfBlows", "Anger", "Dropkick")) >= 2
            ):
                features["relic/choker/anti_spam"] = 1
            if rid == "HoveringKite" and sum(deck.get(c, 0) for c in SILENT_DISCARD) >= 2:
                features["relic/kite/has_discard"] = 1
            if rid == "WristBlade" and sum(deck.get(c, 0) for c in SILENT_SHIV) >= 1:
                features["relic/wristblade/has_shiv"] = 1
            if rid == "Inserter" and deck.get("Consume", 0) > 0:
                features["relic/inserter/has_consume"] = 1
            if rid == "VioletLotus" and sum(deck.get(c, 0) for c in WATCHER_STANCE) >= 3:
                features["relic/lotus/has_stance"] = 1
            if rid == "Mark of Pain" and (deck.get("Evolve", 0) > 0 or deck.get("Second Wind", 0) > 0 or "Medical Kit" in relics):
                features["relic/mark_of_pain/clearable"] = 1
        return features

    if token == "skip":
        features = {"skip": 1, f"skip/{stage}": 1, f"skip/{character}": 1}
        if deck:
            size = sum(deck.values())
            if character == "WATCHER":
                size_band = "small" if size <= 12 else "medium" if size <= 18 else "large"
            elif character == "THE_SILENT":
                size_band = "small" if size <= 20 else "medium" if size <= 30 else "large"
            else:
                size_band = "small" if size <= 16 else "medium" if size <= 26 else "large"
            counts = role_counts(deck)
            features[f"skip/size/{character}/{size_band}"] = 1
            features[f"skip/size/{character}/{size_band}/{stage}"] = 1
            if floor <= 8 and counts["damage"] < 2:
                features[f"skip/{character}/need_damage"] = 1
        return features

    card = token.removeprefix("card:")
    raw_base, _, upgrade = card.partition("+")
    base = canonical_card_base(raw_base)
    features = {f"card/{base}": 1, f"card/{base}/{stage}": 1, "upgraded": int(bool(upgrade))}
    for role, cards in ROLE_CARDS.items():
        if base in cards:
            features[f"{role}/{character}/{stage}"] = 1

    if deck:
        counts = role_counts(deck)
        copies = deck.get(base, 0)
        if copies == 0:
            features[f"card/new/{character}"] = 1
        else:
            features[f"card/dup/{character}"] = 1
            features[f"card/dup/{character}/{stage}"] = 1
            features[f"card/{base}/dup"] = 1
        needs = {
            "damage": (floor <= 8 and counts["damage"] < 2) or counts["damage"] < 3,
            "block": (floor > 17 and counts["block"] < 4) or counts["block"] < 2,
            "area": counts["area"] == 0,
            "scaling": floor > 7 and counts["scaling"] < 2,
            "draw": floor > 7 and counts["draw"] < 2,
        }
        for role, needed in needs.items():
            if needed and base in ROLE_CARDS[role]:
                features[f"fills/{character}/{role}"] = 1
        if has_exhaust_engine(deck, relics) and (base in EXHAUST_SOURCES or base in {"Feel No Pain", "Dark Embrace", "Sentinel"}):
            features["syn/exhaust"] = 1
        if has_strength_scaling(deck, relics) and base in MULTI_HIT_ATTACKS:
            features["syn/strength_multi"] = 1
        if character == "THE_SILENT":
            if sum(deck.get(c, 0) for c in SILENT_POISON) >= 1 and base in SILENT_POISON:
                features["syn/silent_poison"] = 1
            if sum(deck.get(c, 0) for c in SILENT_SHIV) >= 1 and base in (SILENT_SHIV | {"After Image", "Finisher", "Envenom"}):
                features["syn/silent_shiv"] = 1
            if sum(deck.get(c, 0) for c in SILENT_DISCARD) >= 2 and base in SILENT_DISCARD:
                features["syn/silent_discard"] = 1
        elif character == "DEFECT":
            if (sum(deck.get(c, 0) for c in DEFECT_FOCUS) >= 1 or bool(relics & DEFECT_FOCUS)) and base in (DEFECT_ORBS | DEFECT_FOCUS):
                features["syn/defect_orb_focus"] = 1
            if sum(deck.get(c, 0) for c in ("Gash", "All For One", "FTL", "Beam Cell", "Go for the Eyes", "Turbo")) >= 2 and base in {"Gash", "All For One", "Hologram", "Rebound", "Scrape"}:
                features["syn/defect_zero_cost"] = 1
        elif character == "WATCHER":
            if sum(deck.get(c, 0) for c in WATCHER_STANCE) >= 3 and base in WATCHER_STANCE:
                features["syn/watcher_stance"] = 1
            if sum(deck.get(c, 0) for c in WATCHER_SCRY) >= 1 and base in WATCHER_SCRY:
                features["syn/watcher_scry"] = 1
        # Cost-interacted Snecko Eye and 4+ energy features (discriminates high-cost vs 0-cost candidates!)
        cost_band = card_cost_band(base)
        if "Snecko Eye" in relics:
            features[f"relic/snecko/{cost_band}"] = 1
            if base in ROLE_CARDS["draw"]:
                features["relic/snecko/draw"] = 1
        if 3 + sum(1 for r in ENERGY_RELICS if r in relics) >= 4:
            features[f"energy/4plus/{cost_band}"] = 1
        if act_boss:
            for role in ("damage", "block", "area", "scaling", "draw"):
                if base in ROLE_CARDS[role]:
                    features[f"boss/{act_boss}/{role}"] = 1
    return features


def linear_score(weights, features):
    return sum(weights.get(feature, 0) * value for feature, value in features.items())


def boss_relic_prior(state, options, model, weight=1.0):
    """Centered softmax prior over offered boss relics when `a20_heart` includes `boss_relics`."""
    if not model or state.get("ascension_level") != 20:
        return {}
    weights = task_weights_for(model, "boss_relics", state.get("class"))
    if not weights:
        return {}
    relics_offered = state.get("screen_state", {}).get("relics", [])
    tokens = {}
    for option in options:
        if option["action"] == "choose" and 0 <= option["index"] < len(relics_offered):
            rid = canonical_relic_id(relics_offered[option["index"]].get("id"))
            if rid:
                tokens[option["token"]] = f"relic:{rid}"
    if len(tokens) < 2:
        return {}
    deck_ctx = context_from_state(state)
    floor = state.get("floor", 17)
    raw = {
        opt_token: linear_score(
            weights,
            choice_features("boss_relics", feat_token, state["class"], floor, deck_context=deck_ctx),
        )
        for opt_token, feat_token in tokens.items()
    }
    top = max(raw.values())
    masses = {token: math.exp(value - top) for token, value in raw.items()}
    total = sum(masses.values())
    mean = 1 / len(masses)
    return {token: weight * (mass / total - mean) for token, mass in masses.items()}


def trained_choice(state, options, model):
    screen = state["screen_type"]
    if state.get("ascension_level") != 20 or not model:
        return None
    if screen == "REST":
        task = "camp"
        choices = [(o, o["token"].removeprefix("choose:")) for o in options if o["action"] == "choose"]
        if any(token not in {"rest", "smith", "recall"} for _, token in choices):
            return None
    elif screen == "CARD_REWARD" and state.get("decision", {}).get("area") == "deckbuilding":
        task = "cards"
        choices = []
        for option in options:
            token = option["token"]
            if token.startswith("card:"):
                card = state["screen_state"]["cards"][option["index"]]
                token = "card:" + canonical_card_base(token.removeprefix("card:"))
                token += "+" if card.get("upgrades", 0) else ""
            elif token == "choose:bowl":
                token = "skip"
            elif token != "skip":
                continue
            choices.append((option, token))
        if not any(token == "skip" for _, token in choices):
            return None
    else:
        return None
    if not choices:
        return None
    weights = task_weights_for(model, task, state.get("class"))
    if not weights:
        return None
    deck_ctx = context_from_state(state)

    def rank(choice):
        option, token = choice
        features = choice_features(
            task, token, state["class"], state["floor"],
            state.get("current_hp", 1) / max(1, state.get("max_hp", 1)),
            deck_context=deck_ctx,
        )
        return linear_score(weights, features), option["token"] == "choose:bowl"

    return max(choices, key=rank)[0]
