"""Lightweight deck-aware linear choice models for A20 Heart runs."""

from run_strategy import (
    ENERGY_RELICS, EXHAUST_SOURCES, MULTI_HIT_ATTACKS, ROLE_CARDS,
    deck_counts, has_exhaust_engine, has_strength_scaling, relic_ids, role_counts,
)


def context_from_state(state):
    """Extract pre-choice deck, relic, and boss context from a live state snapshot."""
    deck = deck_counts(state)
    if not deck:
        return None
    return {
        "deck": deck,
        "relics": relic_ids(state),
        "act_boss": state.get("act_boss"),
    }


def choice_features(task, token, character, floor, hp_ratio=1, deck_context=None):
    stage = "opening" if floor <= 7 else "act1" if floor <= 17 else "act2" if floor <= 34 else "late"
    if task == "camp":
        hp_band = min(4, int(hp_ratio * 5))
        features = {
            token: 1, f"{token}/{stage}": 1, f"{token}/hp": hp_ratio,
            f"{token}/hp{hp_band}": 1, f"{token}/last": int(floor in {15, 32, 49}),
            f"{token}/act3": int(35 <= floor <= 49), f"{token}/floor": floor / 56,
        }
        if deck_context and deck_context.get("relics"):
            relics = deck_context["relics"]
            if "Pantograph" in relics and floor in {15, 32, 49}:
                features[f"{token}/pantograph_boss"] = 1
        return features

    deck = deck_context.get("deck") if deck_context else None
    relics = deck_context.get("relics", set()) if deck_context else set()
    act_boss = deck_context.get("act_boss") if deck_context else None

    if token == "skip":
        features = {"skip": 1, f"skip/{stage}": 1, f"skip/{character}": 1}
        if deck:
            size = sum(deck.values())
            size_band = "small" if size <= 16 else "medium" if size <= 26 else "large"
            counts = role_counts(deck)
            features[f"skip/size/{size_band}"] = 1
            features[f"skip/size/{size_band}/{stage}"] = 1
            if floor <= 8 and counts["damage"] < 2:
                features["skip/need_damage"] = 1
        return features

    card = token.removeprefix("card:")
    base, _, upgrade = card.partition("+")
    features = {f"card/{base}": 1, f"card/{base}/{stage}": 1, "upgraded": int(bool(upgrade))}
    for role, cards in ROLE_CARDS.items():
        if base in cards:
            features[f"{role}/{stage}"] = 1

    if deck:
        counts = role_counts(deck)
        copies = deck.get(base, 0)
        if copies == 0:
            features["card/new"] = 1
        else:
            features["card/dup"] = 1
            features[f"card/dup/{stage}"] = 1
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
                features[f"fills/{role}"] = 1
        if has_exhaust_engine(deck, relics) and (base in EXHAUST_SOURCES or base in {"Feel No Pain", "Dark Embrace", "Sentinel"}):
            features["syn/exhaust"] = 1
        if has_strength_scaling(deck, relics) and base in MULTI_HIT_ATTACKS:
            features["syn/strength_multi"] = 1
        if "Snecko Eye" in relics:
            features["relic/snecko"] = 1
        if 3 + sum(1 for r in ENERGY_RELICS if r in relics) >= 4:
            features["energy/4plus"] = 1
        if act_boss:
            for role in ("damage", "block", "area", "scaling", "draw"):
                if base in ROLE_CARDS[role]:
                    features[f"boss/{act_boss}/{role}"] = 1
    return features


def linear_score(weights, features):
    return sum(weights.get(feature, 0) * value for feature, value in features.items())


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
    deck_ctx = context_from_state(state)

    def rank(choice):
        option, token = choice
        features = choice_features(
            task, token, state["class"], state["floor"],
            state.get("current_hp", 1) / max(1, state.get("max_hp", 1)),
            deck_context=deck_ctx,
        )
        return linear_score(model[task], features), option["token"] == "choose:bowl"

    return max(choices, key=rank)[0]
