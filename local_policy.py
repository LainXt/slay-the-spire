"""Local action selection and shared features for offline imitation training."""

import json
import math
import re
from pathlib import Path

from canonical_ids import canonical_card_base
from decision import is_combat
from expert_policy import comparison_votes, preferred_token, state_features
from heart_policy import (
    boss_relic_prior, choice_features, context_from_state, linear_score, task_weights_for, trained_choice,
)
from run_strategy import (
    boss_relic_score, card_value, deck_counts, grid_score, path_score,
    relic_ids, reward_score, shop_score, transform_value,
)


AREAS = ("route", "deckbuilding", "combat", "event")
DEFAULT_POLICY_DIR = Path(__file__).resolve().with_name("policies")
MIN_OBSERVATIONS = 4
ACTION_FIELDS = ("action", "index", "target")
STARTERS = {"Strike_R", "Bash", "Defend_R"}


def action_key(action):
    return tuple(action.get(field) for field in ACTION_FIELDS)


def phase_keys(character, screen, floor):
    base = f"{character}/{screen}"
    stage = "early" if floor <= 8 else "act1" if floor <= 17 else "later"
    return base, f"{base}/{stage}"


def candidates(state):
    area = state.get("decision", {}).get("area")
    context = state.get("decision", {}).get("context", {})
    screen = state.get("screen_type")
    screen_state = state.get("screen_state", {})
    actions = state.get("actions", [])
    branches = {branch["index"]: branch for branch in context.get("branches", [])}
    hand = state.get("combat", {}).get("hand", [])
    event_id = screen_state.get("event_id") or screen_state.get("event_name") or ""
    results = []
    for action in actions:
        command = action["action"]
        index = action.get("index")
        token = command
        if command == "choose":
            if area == "route" and index in branches:
                branch = branches[index]
                token = "boss" if "boss" in branch else f'room:{branch["node"].get("symbol", "?")}'
            elif screen == "CARD_REWARD" and index < len(screen_state.get("cards", [])):
                card = screen_state["cards"][index]
                token = f'card:{card["id"]}'
            elif screen == "CARD_REWARD" and action["label"].casefold().strip() in {"skip", "跳过"}:
                token = "skip"
            elif screen == "COMBAT_REWARD" and index < len(screen_state.get("rewards", [])):
                reward_type = screen_state["rewards"][index].get("reward_type", action["label"])
                token = f"choose:{reward_type.casefold()}"
            elif screen == "EVENT" and event_id:
                token = f'{event_id.casefold()}:{action["label"].casefold()}'
            else:
                token = f'choose:{action["label"].casefold()}'
        elif screen == "CARD_REWARD" and command in {"return", "cancel", "leave"} and screen_state.get("skip_available"):
            token = "skip"
        elif command == "play_card":
            token = f'card:{hand[index]["id"]}'
        elif command == "use_potion":
            token = f'potion:{state["potions"][index]["id"]}'
        for target in action.get("target_indices", [None]):
            candidate = {"action": command, "token": token}
            if screen in {"GRID", "SHOP_SCREEN"} and command == "choose":
                card_ids = {card["id"] for card in screen_state.get("cards", [])
                            if card["name"].casefold() == action["label"].casefold()}
                if len(card_ids) == 1:
                    candidate["expert_token"] = f"card:{next(iter(card_ids))}"
            if index is not None:
                candidate["index"] = index
            if target is not None:
                candidate["target"] = target
                monster = state["combat"]["monsters"][target]
                hp = monster["current_hp"] + monster["block"]
                threat = monster.get("intent", "").startswith("ATTACK")
                candidate["token"] += f':{target_profile(hp, threat)}'
            results.append(candidate)
    return results


def target_profile(hp, attacking):
    return f'{"attack" if attacking else "other"}:{"low" if hp <= 10 else "high"}'


def combat_keys(base, starter_only, damage, block, energy):
    base += "/starter" if starter_only else "/general"
    pressure = "attack" if damage > block else "safe"
    return base, f"{base}/{pressure}/{energy}"


def decision_keys(state):
    base, stage = phase_keys(state["class"], state["screen_type"], state.get("floor", 0))
    area = state.get("decision", {}).get("area")
    if area == "combat" and state.get("combat"):
        combat = state["combat"]
        context = state["decision"]["context"]
        monsters = [monster for monster in combat["monsters"] if not monster["is_gone"] and not monster["half_dead"]]
        starter_only = (len(monsters) == 1 and not combat["player"].get("powers")
                        and not context.get("unknown_intent_targets")
                        and all(card["id"] in STARTERS for card in combat["hand"] if card["is_playable"]))
        return combat_keys(base, starter_only, context["visible_attack_damage_before_block"],
                           combat["player"]["block"], combat["player"]["energy"])
    if area in {"route", "event"}:
        health = "low" if state.get("current_hp", 0) * 2 < state.get("max_hp", 1) else "healthy"
        return base, f"{stage}/{health}"
    return base, stage


def learned_score(model, keys, token):
    for key in reversed(keys):
        record = model.get(key, {}).get(token)
        if record and record[1] >= MIN_OBSERVATIONS:
            picked, offered = record
            return (picked + 1) / (offered + 2)
    return None


def load_policies(directory, heart_path=None):
    models = {}
    for area in ("route", "deckbuilding", "event"):
        path = directory / f"{area}.json"
        if path.exists():
            model = json.loads(path.read_text(encoding="utf-8"))
            if model.get("version") != 1 or model.get("area") != area:
                raise ValueError(f"Incompatible policy file: {path}")
            models[area] = model["counts"]
    if heart_path is not None:
        path = heart_path
    else:
        expanded = directory / "heart-expanded.json"
        path = expanded if expanded.exists() else directory / "heart.json"
    if heart_path is not None or path.exists():
        heart = json.loads(path.read_text(encoding="utf-8"))
        if (
            heart.get("version") not in {1, 2, 3}
            or not all(isinstance(heart.get(t), dict) for t in ("cards", "camp"))
            or ("boss_relics" in heart and not isinstance(heart["boss_relics"], dict))
            or ("by_character" in heart and not isinstance(heart["by_character"], dict))
        ):
            raise ValueError(f"Incompatible policy file: {path}")
        models["a20_heart"] = heart
    return models


def choose_action(state, models, expert=None, rl_policy=None):
    if not state.get("ready_for_command") or state.get("screen_type") == "GAME_OVER" or is_combat(state):
        return None
    options = candidates(state)
    if not options:
        return None

    area = state.get("decision", {}).get("area")
    if state.get("ascension_level") == 20:
        keys = state.get("keys", {})
        required = None
        if state["screen_type"] == "COMBAT_REWARD":
            if keys.get("sapphire") is False:
                required = "choose:sapphire_key"
            if keys.get("emerald") is False and any(o["token"] == "choose:emerald_key" for o in options):
                required = "choose:emerald_key"
        elif state["screen_type"] == "REST" and state.get("act") == 3 and state.get("floor", 0) >= 49 and keys.get("ruby") is False:
            required = "choose:recall"
        key_action = next((o for o in options if o["token"] == required), None)
        if key_action:
            return key_action, "rules"
        if area == "route" and state.get("act") == 3 and keys.get("emerald") is False:
            branches = state["decision"]["context"]["branches"]
            burning_routes = {branch["index"] for branch in branches
                              if branch.get("nearest_rooms", {}).get("burning_elite")}
            if burning_routes:
                options = [option for option in options
                           if option["action"] == "choose" and option["index"] in burning_routes]
    scores = [(option, fallback_score(state, option)) for option in options]
    immediate = [(option, score) for option, score in scores if score is not None and score >= 90]
    if immediate:
        return max(immediate, key=lambda item: item[1])[0], "rules"
    if rl_policy is not None:
        rl_choice = rl_policy.choose(state, options, heart_model=models.get("a20_heart"))
        if rl_choice is not None:
            return rl_choice, "rl"
    rest = rest_rule(state, scores)
    if rest is not None:
        return rest, "rules"
    trained = None
    if not deck_aware_reward(state):
        # The A20 linear model only sees card identity and floor. When the deck is
        # visible, it becomes a small prior inside the deck-aware ranking instead.
        trained = trained_choice(state, options, models.get("a20_heart"))
    baseline = (trained, "learned") if trained else baseline_action(state, models, area, scores)
    if expert and expert[0]:
        learned = expert_action(state, area, scores, baseline, expert)
        if learned is not None:
            return learned, "expert"
    return baseline


def deck_aware_reward(state):
    return (state.get("screen_type") == "CARD_REWARD" and state.get("decision", {}).get("area") == "deckbuilding"
            and bool(state.get("decision", {}).get("context", {}).get("deck")))


def rest_rule(state, scores):
    """Clear-cut campfire calls that a floor/HP-only model must not override."""
    if state.get("screen_type") != "REST":
        return None
    rest_actions = {option["token"]: option for option, score in scores if score is not None}
    if not {"choose:rest", "choose:smith"} <= rest_actions.keys():
        return None
    relics = relic_ids(state)
    if relics & {"Mark of the Bloom", "Coffee Dripper"}:
        return None
    max_hp = max(1, state["max_hp"])
    effective_hp = state["current_hp"]
    floor = state.get("floor", 0)
    before_boss = floor in {15, 32, 49, 53}
    if floor in {15, 32, 49} and "Pantograph" in relics:
        effective_hp = min(max_hp, effective_hp + 25)
    hp = effective_hp / max_hp
    # Raise safety threshold slightly if recent fights in this act have been bleeding HP.
    history = state.get("decision", {}).get("context", {}).get("combat_history") or ()
    recent = [e["hp_loss"] for e in history[-3:] if e.get("act") == state.get("act", 1) and isinstance(e.get("hp_loss"), (int, float))]
    bleeding = bool(recent) and (sum(recent) / len(recent)) >= 16
    low_band = 0.52 if (bleeding or state.get("act", 1) >= 2) else 0.42
    if floor == 53:
        boss_band = 0.80
    elif floor in {32, 49}:
        boss_band = 0.76 if bleeding else 0.72
    elif floor == 15 and state.get("act_boss") == "Hexaghost":
        # Hexaghost Turn 2 Divider scales with current HP (floor(hp/12)+1): resting above 45% HP
        # increases incoming damage while sacrificing a crucial offensive upgrade!
        boss_band = 0.44
    else:
        boss_band = 0.66 if bleeding else 0.62
    if hp < low_band or (before_boss and hp < boss_band):
        return rest_actions["choose:rest"]
    return None


def heart_prior(state, options, model, weight=1.5):
    """Softmax of the A20 Heart imitation model, centred on zero, for use as a tie-breaker."""
    if not model or state.get("ascension_level") != 20:
        return {}
    weights = task_weights_for(model, "cards", state.get("class"))
    if not weights:
        return {}
    tokens = {}
    for option in options:
        token = option["token"]
        if token.startswith("card:"):
            card = state["screen_state"]["cards"][option["index"]]
            base = canonical_card_base(token.removeprefix("card:"))
            tokens[token] = f"card:{base}" + ("+" if card.get("upgrades", 0) else "")
        elif token in {"skip", "choose:bowl"}:
            tokens[token] = "skip"
    if len(tokens) < 2:
        return {}
    hp = state.get("current_hp", 1) / max(1, state.get("max_hp", 1))
    deck_ctx = context_from_state(state)
    raw = {token: linear_score(weights, choice_features("cards", feature, state["class"], state.get("floor", 0), hp, deck_context=deck_ctx))
           for token, feature in tokens.items()}
    top = max(raw.values())
    masses = {token: math.exp(value - top) for token, value in raw.items()}
    total = sum(masses.values())
    mean = 1 / len(masses)
    return {token: weight * (mass / total - mean) for token, mass in masses.items()}


def baseline_action(state, models, area, scores):
    contextual = [(option, score) for option, score in scores if score is not None]
    if state["screen_type"] == "REST":
        # Outside the ambiguous middle band, actual health overrides the small event dataset.
        rest_actions = {option["token"]: option for option, _ in contextual}
        if {"choose:rest", "choose:smith"} <= rest_actions.keys():
            hp = state["current_hp"] / max(1, state["max_hp"])
            if hp < .4 and not any(r["id"] == "Mark of the Bloom" for r in state.get("relics", ())):
                return rest_actions["choose:rest"], "rules"
            ordinary = {"choose:rest", "choose:smith", "choose:recall"}
            if hp >= .65 and all(o["token"] in ordinary for o, _ in scores if o["action"] == "choose"):
                return rest_actions["choose:smith"], "rules"
    if contextual and state["screen_type"] == "BOSS_REWARD":
        relic_prior = boss_relic_prior(state, [option for option, _ in contextual], models.get("a20_heart"))
        return max(contextual, key=lambda item: item[1] + relic_prior.get(item[0]["token"], 0.0))[0], "rules"
    if contextual and (area == "route" or deck_aware_reward(state)):
        counts = models.get(area, {})
        keys = decision_keys(state)
        heart = heart_prior(state, [option for option, _ in contextual], models.get("a20_heart")) \
            if area == "deckbuilding" else {}

        def rank(item):
            option, value = item
            picked = learned_score(counts, keys, option["token"])
            # Historical pick rates are a small prior. Skip has a neutral score.
            prior = 0 if option["token"] == "skip" or picked is None else .5 * (picked - .5)
            return value + prior + heart.get(option["token"], 0), option["token"] == "skip"

        return max(contextual, key=rank)[0], "rules"
    if contextual and state["screen_type"] == "EVENT":
        vals = [score for _, score in contextual]
        if max(vals) > min(vals):
            return max(contextual, key=lambda item: item[1])[0], "rules"
    if area in models:
        keys = decision_keys(state)
        known = []
        for option, fallback in scores:
            score = learned_score(models[area], keys, option["token"])
            if score is not None:
                known.append((option, score, fallback or 0))
        if known:
            best, _, _ = max(known, key=lambda item: (item[1], item[2], target_priority(state, item[0])))
            return best, "learned"

    supported = [(option, score) for option, score in scores if score is not None]
    if supported:
        return max(supported, key=lambda item: item[1])[0], "rules"
    if len(scores) == 1 and scores[0][0]["action"] in {"proceed", "confirm", "end_turn"}:
        return scores[0][0], "forced"
    return None


def expert_action(state, area, scores, baseline, expert):
    def token_for(option):
        return option.get("expert_token", option["token"])

    # Back buttons on map or reward screens are irrelevant to a room or card choice.
    eligible = [(option, score) for option, score in scores
                if option["action"] not in {"return", "cancel", "confirm"} or option["token"] == "skip"]
    tokens = {token_for(option) for option, _ in eligible}
    incumbent = token_for(baseline[0]) if baseline is not None else None
    rules, modes = expert
    votes = comparison_votes(rules, state.get("class"), area, state.get("screen_type"), state_features(state), tokens, modes)
    winner = preferred_token(votes, tokens, incumbent)
    if winner is None:
        return None
    return max(((option, score) for option, score in eligible if token_for(option) == winner),
               key=lambda item: (item[1] if item[1] is not None else -1000, target_priority(state, item[0])))[0]


def fallback_score(state, option):
    area = state.get("decision", {}).get("area")
    if option["action"] == "use_potion":
        return potion_score(state, option)
    if area == "route":
        return route_score(state, option)
    if area == "deckbuilding" and state["screen_type"] == "CARD_REWARD":
        if state.get("decision", {}).get("context", {}).get("deck") is not None:
            return reward_score(state, option)
    if area == "deckbuilding" and state["screen_type"] == "GRID":
        return grid_score(state, option)
    if area == "deckbuilding" and state["screen_type"] == "SHOP_SCREEN":
        return shop_score(state, option)
    if area == "event":
        return event_score(state, option)
    return None


def target_priority(state, option):
    if "target" not in option or "combat" not in state:
        return 0
    monster = state["combat"]["monsters"][option["target"]]
    return -(monster["current_hp"] + monster["block"])


def route_score(state, option):
    if option["token"] == "boss":
        return 0
    branch = next((branch for branch in state["decision"]["context"]["branches"]
                   if branch["index"] == option.get("index")), None)
    if branch is None:
        return None
    if branch.get("paths"):
        value = max(path_score(state, path) for path in branch["paths"])
        distance = branch.get("nearest_rooms", {}).get("burning_elite")
        if (distance and state.get("ascension_level") == 20 and state.get("keys", {}).get("emerald") is False
                and state["current_hp"] >= .6 * state["max_hp"]):
            value += 2.5 / distance
        return value
    nearby = branch["nearest_rooms"]
    health = state["current_hp"] / max(1, state["max_hp"])
    score = {"M": 2, "E": 2 if health >= .8 else -5, "R": 4 if health < .6 else 1,
             "?": 1, "$": 2 if state["gold"] >= 110 else 0, "T": 4}.get(branch["node"].get("symbol"), 0)
    if "campfire" in nearby and health < .65:
        score += 4 / nearby["campfire"]
    if "shop" in nearby and state["gold"] >= 110:
        score += 2 / nearby["shop"]
    return score


def potion_score(state, option):
    potion = state["potions"][option["index"]]["id"]
    relics = {relic["id"] for relic in state.get("relics", [])}
    strength = 2 if "SacredBark" in relics else 1
    hp = state["current_hp"]
    missing_hp = state["max_hp"] - hp
    if potion == "Fruit Juice":
        return 94
    if potion == "BloodPotion" and missing_hp >= int(state["max_hp"] * .2 * strength):
        return 94
    if potion == "EntropicBrew" and sum(item["id"] == "Potion Slot" for item in state["potions"]) >= 2:
        return 94
    return None


def event_score(state, option):
    command = option["action"]
    token = option["token"]
    screen = state["screen_type"]
    if screen == "EVENT" and token.startswith(("neow event:", "neow:")):
        label = token.split(":", 1)[1].strip().rstrip(".。")
        if label in {"talk", "交谈", "对话", "leave", "离开"}:
            return 1
        # Match whole, cost-free blessings. Paid offers can contain the same reward text.
        if label in {"obtain a random common relic", "获得一件随机普通遗物"}:
            return 5
        if label in {"enemies in your next three combats have 1 hp", "接下来的三场战斗中敌人只有 1 点生命",
                     "enemies in your next 3 combats have 1 hp", "obtain neow's lament"}:
            return 4.2
        if label in {"obtain 100 gold", "获得 100 金币"}:
            return 3.8
        if label in {"choose a card to obtain", "选择一张牌加入牌组", "choose a colorless card to obtain",
                     "选择一张无色牌"}:
            return 3.2
        if label in {"obtain a random rare card", "随机获得一张稀有牌", "choose a rare card to obtain",
                     "选择一张稀有牌", "choose a rare colorless card to obtain"}:
            return 3.4
        if label in {"obtain 3 random potions", "obtain three potions", "获得 3 瓶药水"}:
            return 2 + min(2, sum(p["id"] == "Potion Slot" for p in state.get("potions", [])))
        if label in {"upgrade a card", "升级一张牌", "从牌组中移除一张牌", "remove a card from your deck",
                     "remove a card", "transform a card", "变化一张牌"}:
            return 3
        if re.fullmatch(r"(?:最大生命值|max hp)\s*\+\s*\d+%?", label):
            return 2.2
        if re.search(r"replace your starter relic|lose your starter relic|替换你的初始遗物", label):
            return 1.2 if state.get("class") == "IRONCLAD" else 2.8
        # Paid Neow offers (downside + major upside): evaluate upside minus penalty.
        has_curse = bool(re.search(r"curse|诅咒", label))
        if not has_curse and re.search(r"(?:250\s*gold|250\s*金币)", label):
            return 4.3
        if not has_curse and re.search(r"rare relic|稀有遗物", label):
            return 4.6
        if not has_curse and re.search(r"(?:remove (?:two|2)|移除 2|transform (?:two|2)|变化 2)", label):
            return 4.1
        if not has_curse and re.search(r"choose a rare (?:colorless )?card", label):
            return 3.6
        if not has_curse and re.search(r"max hp\s*\+\s*20%", label):
            return 2.6
    if screen == "EVENT" and command == "choose":
        label = token.partition(":")[2].strip()
        if sum(a["action"] == "choose" for a in state["actions"]) == 1 and not any(
                a["action"] in {"leave", "return", "skip", "cancel", "proceed"} for a in state["actions"]):
            return 1
        event = state["screen_state"].get("event_id")
        relics = relic_ids(state)
        hp = state.get("current_hp", 1)
        max_hp = max(1, state.get("max_hp", 1))
        hp_ratio = hp / max_hp
        has_omamori = any(
            r.get("id") == "Omamori" and r.get("counter", 0) > 0
            for r in state.get("relics", ())
            if isinstance(r, dict)
        )
        if event == "Shining Light" and label in {"enter", "走进"}:
            # Costs 20% max HP (30% on A15+). Leave enough HP for the next fight.
            cost = max_hp * (.30 if state.get("ascension_level", 0) >= 15 else .20)
            return 2 if hp - cost >= max_hp * .55 else -1
        if event == "The Library":
            preview = state["screen_state"].get("library_cards", [])
            values = [v for card in preview if (v := card_value(state, card)) is not None]
            if len(values) == 20:
                if label in {"阅读", "read"}:
                    return max(values)
                if label in {"睡觉", "sleep"}:
                    if "Mark of the Bloom" in relics:
                        return 0
                    fraction = .2 if state.get("ascension_level", 0) >= 15 else .33
                    missing = max_hp - hp
                    return min(missing, round(max_hp * fraction)) / (4 if missing > max_hp / 2 else 7)
            if label in {"睡觉", "sleep"}:
                return 4 if hp < .65 * max_hp and "Mark of the Bloom" not in relics else 0
            if label in {"阅读", "read"}:
                return 2
        if event == "Masked Bandits":
            if label.rstrip("!！") in {"战斗", "fight"}:
                return 3 if state["gold"] >= 50 and hp >= .6 * max_hp else -2
            if label in {"付钱", "pay"}:
                return 1
        if event in {"MindBloom", "Mind Bloom"}:
            if label in {"i am war", "我即战争"}:
                return 5.0 if hp_ratio >= 0.45 else -1.0
            if label in {"i am awake", "我即觉醒"}:
                has_revive = bool(relics & {"Lizard Tail", "Meat on the Bone"}) or any(
                    p.get("id") == "FairyPotion" for p in state.get("potions", ())
                ) or deck_counts(state)["Reaper"] > 0
                return 2.0 if (hp_ratio >= 0.85 and not has_revive) else -5.0
            if label in {"i am rich", "我即富有"}:
                omamori_charges = sum(r.get("counter", 0) for r in state.get("relics", ()) if r.get("id") == "Omamori")
                return 3.5 if omamori_charges >= 2 else -4.0
            if label in {"i am healthy", "我即健康"}:
                return 2.5 if (hp_ratio < 0.35 and "Mark of the Bloom" not in relics) else -2.0
        if event in {"Ghosts", "Council of Ghosts"}:
            if label in {"accept", "接受"}:
                deck = deck_counts(state)
                if "Toxic Egg 2" in relics or deck["Well Laid Plans"] > 0 or deck["Burst"] > 0 or deck["Echo Form"] > 0:
                    return 4.5
                # On A15+, Council of Ghosts only grants 3 unupgraded Ethereal Apparitions for -50% Max HP!
                # Avoid dropping Ironclad to ~37 Max HP unless Toxic Egg / Pyramid / Barricade supports it.
                if state.get("ascension_level", 0) >= 15 and state.get("class") == "IRONCLAD":
                    if "Runic Pyramid" in relics or deck["Barricade"] > 0 or "Strange Spoon" in relics:
                        return 2.2 if (max_hp >= 65 and deck["Feed"] == 0) else -1.5
                    return -1.5
                return 3.2 if (max_hp >= 50 and hp >= 22 and deck["Feed"] == 0) else -1.0
            if label in {"refuse", "拒绝"}:
                return 1.5
        if event == "Secret Portal":
            # Never teleport straight to Act 3 Boss skipping Burning Elite, keys, relics, and campfires!
            if label in {"leave", "离开"}:
                return 5.0
            return -10.0
        if event in {"Vampires", "Vampires(?)"}:
            deck = deck_counts(state)
            strikes = sum(copies for cid, copies in deck.items() if cid.startswith("Strike_"))
            if "blood vial" in label or "血瓶" in label:
                return 3.8 if strikes >= 3 else 2.2
            if label in {"accept", "接受"}:
                return 2.6 if (strikes >= 4 and deck["Feed"] == 0 and hp_ratio < 0.85 and state.get("class") != "WATCHER") else -1.5
            if label in {"refuse", "拒绝"}:
                return 1.5
        if event in {"Colosseum", "The Colosseum"}:
            if label in {"victory", "胜利"}:
                return 3.6 if hp_ratio >= 0.6 else -1.0
            if label in {"cowardice", "懦弱"}:
                return 1.2
        if event in {"Drug Dealer", "Augmenter"}:
            deck = deck_counts(state)
            basics = sum(copies for cid, copies in deck.items() if cid.startswith(("Strike_", "Defend_")))
            if "mutagen" in label or "诱变" in label:
                return 3.8 if (relics & {"Orange Pellets", "Clockwork Souvenir"} or state.get("class") in {"IRONCLAD", "WATCHER"}) else 2.8
            if "test subject" in label or "实验对象" in label or "transform" in label or "变化" in label:
                return 3.5 if basics >= 5 else 2.0
            if "j.a.x" in label:
                return 1.0
        if event == "The Mausoleum":
            if label in {"open coffin", "打开棺材"}:
                return 3.4 if (has_omamori or "Blue Candle" in relics) else -0.5
        if event == "Big Fish":
            if label in {"banana", "香蕉"}:
                return 4.0 if (hp_ratio < 0.65 and "Mark of the Bloom" not in relics) else 0.5
            if label in {"donut", "甜甜圈"}:
                return 2.8
            if label in {"box", "盒子"}:
                return 3.5 if has_omamori else -1.5
        if event == "Back to Basics":
            deck = deck_counts(state)
            basics = sum(copies for cid, copies in deck.items() if cid.startswith(("Strike_", "Defend_")))
            if label in {"simplicity", "简化"}:
                return 3.5 if basics >= 5 else 1.5
            if label in {"elegance", "优雅"}:
                return 3.0 if basics <= 4 else 2.0
        if event == "Scrap Ooze":
            if label in {"reach inside", "伸手进去"}:
                return 2.5 if hp_ratio >= 0.55 else -2.0
        if event == "Golden Idol":
            if label in {"take", "拿走"}:
                return 3.5 if hp_ratio >= 0.55 else 0.5
            if label in {"hide", "躲藏"}:
                return 2.5
            if label in {"smash", "猛砸"}:
                return 2.0 if hp_ratio >= 0.65 else -1.0
            if label in {"outrun", "逃跑"}:
                return 3.0 if has_omamori else -2.0
        if event == "Forgotten Altar":
            sac_cost = round(max_hp * 0.35)
            if "golden idol" in label or "神像" in label:
                return 5.0
            if label in {"sacrifice", "献祭"}:
                return 2.2 if hp >= sac_cost + 18 else -10.0
            if label in {"desecrate", "亵渎"}:
                return 3.0 if has_omamori else 0.5
        if event == "Knowing Skull":
            # Never loop HP-draining options into death! Leave safely once low or after 1 grab.
            if label in {"leave", "离开"}:
                return 3.0 if hp < 45 else 1.5
            if "pick me up" in label or "药水" in label:
                has_slot = any(p.get("id") == "Potion Slot" for p in state.get("potions", ()))
                return 2.6 if (has_slot and hp >= 45) else -5.0
            if label in {"riches", "财富"}:
                return 2.2 if hp >= 55 else -5.0
            return -5.0
        if event == "The Nest":
            if "stay" in label or "排队" in label:
                return 3.0 if hp >= 24 else -3.0
            if "smash" in label or "抢" in label:
                return 2.2
        if event == "Mysterious Sphere":
            if "open" in label or "打开" in label:
                return 3.0 if hp_ratio >= 0.65 else -2.0
            if label in {"leave", "离开"}:
                return 1.2
        if event == "Hypnotizing Colored Mushrooms":
            if label in {"stomp", "踩"}:
                return 3.2 if hp_ratio >= 0.50 else -1.0
            if label in {"eat", "吃"}:
                return 1.5
        if event == "The Woman in Blue":
            open_slots = sum(1 for p in state.get("potions", ()) if p.get("id") == "Potion Slot")
            if "3 potion" in label:
                return 3.2 if (open_slots >= 2 and state["gold"] >= 40) else 0.5
            if "2 potion" in label:
                return 2.8 if (open_slots >= 2 and state["gold"] >= 30) else 1.2
            if "1 potion" in label:
                return 2.4 if (open_slots >= 1 and state["gold"] >= 20) else 1.0
            if label in {"leave", "离开"}:
                return 0.2 if hp > 15 else -5.0
        if event == "The Cleric":
            if label in {"heal", "治疗"}:
                return 4.0 if (hp_ratio < 0.65 and "Mark of the Bloom" not in relics) else 0.5
            if label in {"purify", "净化"}:
                return 3.4
            if label in {"leave", "离开"}:
                return 0.5
        if event == "Old Beggar":
            if "gold" in label or "金币" in label:
                return 3.5 if state["gold"] >= 75 else -1.0
            if label in {"leave", "离开"}:
                return 0.5
        if event == "Pleading Vagrant":
            if "gold" in label or "金币" in label:
                return 3.8 if state["gold"] >= 85 else -1.0
            if label in {"rob", "抢劫"}:
                return 2.8 if has_omamori else -1.5
            if label in {"leave", "离开"}:
                return 1.0
        if event == "The Moai Head":
            if "golden idol" in label:
                return 3.2 if hp_ratio >= 0.6 else 1.5
            if "jump" in label or "跳" in label:
                return 3.8 if (hp_ratio < 0.50 and "Mark of the Bloom" not in relics) else -2.0
            if label in {"leave", "离开"}:
                return 1.0
        if event == "Tomb of Lord Red Mask":
            if "don" in label:
                return 4.5
            if "gold" in label:
                return 3.2 if state["gold"] <= 140 else 0.5
            if label in {"leave", "离开"}:
                return 1.0
        if event == "Dead Adventurer":
            if label in {"search", "搜寻"}:
                return 2.5 if hp_ratio >= 0.65 else -1.5
            if label in {"leave", "离开"}:
                return 1.0
        if event in {"Sensory Stone", "SensoryStone"}:
            if label == "recall 1":
                return 2.6
            if label == "recall 2":
                return 2.9 if hp >= 30 else -1.0
            if label == "recall 3":
                return 3.1 if hp >= 45 else -2.0
        if event == "Cursed Tome":
            if label in {"read", "继续阅读", "take", "拿走"}:
                return 3.2 if hp >= 36 else -2.0
            if label in {"stop", "停止", "leave", "离开"}:
                return 1.2
        if event == "Winding Halls":
            if label in {"embrace madness", "拥抱疯狂"}:
                return 2.2 if hp >= round(max_hp * 0.25) + 25 else -5.0
            if label in {"focus", "集中精神"}:
                return 2.4 if (hp_ratio < 0.45 and "Mark of the Bloom" not in relics) else -2.0
            if label in {"retrace your steps", "原路返回"}:
                return 1.8
        if event in {"Upgrade Shrine", "Purifier", "Transmogrifier", "Duplicator", "Lab", "Bonfire Elementals"}:
            if label not in {"leave", "离开"}:
                return 3.0
        if event == "Living Wall" and option.get("index") == 1:
            deck = state.get("decision", {}).get("context", {}).get("deck") or {}
            values = [v for c in deck.get("cards", [])
                      if (v := transform_value(state, c["id"], c.get("upgrades", 0))) is not None]
            if values:
                return max(values)
        if event == "Living Wall" and label in {"grow", "成长"}:
            deck = state["decision"]["context"].get("deck") or {}
            if any(card["type"] != "CURSE" and card["type"] != "STATUS" and not card["upgrades"]
                   for card in deck.get("cards", [])):
                return 2
        text = next((o["text"] for o in state["screen_state"].get("options", [])
                     if o.get("choice_index") == option["index"] and not o.get("disabled")), "")
        if event == "SensoryStone" and label in {"回忆", "recall"} and text:
            return 0 if re.search(r"失去|lose", text, re.IGNORECASE) else 2
        if event == "Falling":
            deck = state["decision"]["context"].get("deck") or {}
            for card in sorted(deck.get("cards", []), key=lambda c: len(c["name"]), reverse=True):
                if text.rstrip(" .。").casefold().endswith(card["name"].casefold()):
                    if card["id"].startswith(("Strike_", "Defend_")):
                        return 4
                    return 1 if card["copies"] > 1 else 0
        if label in {"离开", "leave"}:
            return 0
        # Unknown events still offer legal choices. Compare visible consequences;
        # leave scores zero above, so prefer it to an unquantified trade.
        detail = (text or label).casefold()
        value = -1
        heal = re.search(r"(?:回复|恢复|heal)\s*(\d+)\s*(?:点?生命|hp)", detail)
        loss = re.search(r"(?:失去|lose|take)\s*(\d+)\s*(?:点?(?:生命|伤害)|hp|damage)", detail)
        gold_gain = re.search(r"(?:获得|gain)\s*(\d+)\s*(?:金币|gold)", detail)
        if heal and "Mark of the Bloom" not in relics:
            value += min(int(heal[1]), max_hp - hp) / 4
        if loss:
            value -= int(loss[1]) / 3
            if int(loss[1]) >= hp:
                value -= 100
        if gold_gain:
            value += min(3.0, int(gold_gain[1]) / 50)
        if re.search(r"被诅咒|获得.*诅咒|become cursed", detail) and not has_omamori:
            value -= 3
        if re.search(r"获得.{0,12}遗物|obtain.{0,24}relic", detail):
            value += 3
        return value
    if screen == "COMBAT_REWARD":
        reward_priority = {"choose:gold": 3, "choose:stolen_gold": 3, "choose:relic": 3,
                           "choose:emerald_key": 3, "choose:card": 2}
        has_slot = any(potion["id"] == "Potion Slot" for potion in state["potions"])
        if token == "choose:potion" and has_slot:
            return 3
        if command == "proceed":
            return 0 if all(candidate["action"] != "choose" or (not has_slot and candidate["token"] == "choose:potion")
                            for candidate in candidates(state)) else None
        return reward_priority.get(token)
    if screen == "BOSS_REWARD":
        return boss_relic_score(state, option)
    if screen == "REST":
        relics = relic_ids(state)
        hp_ratio = state["current_hp"] / max(1, state["max_hp"])
        if token == "choose:rest":
            if relics & {"Mark of the Bloom", "Coffee Dripper"}:
                return -10
            return 3 if hp_ratio < 0.5 else 0
        if token == "choose:smith":
            return 1.2
        if token == "choose:lift":
            return 2.2 if hp_ratio >= 0.5 else 0.5
        if token == "choose:dig":
            return 2.0 if hp_ratio >= 0.5 else 0.4
        if token == "choose:toke":
            deck = deck_counts(state)
            strikes = sum(copies for cid, copies in deck.items() if cid.startswith("Strike_"))
            return 1.8 if (hp_ratio >= 0.5 and strikes >= 2) else 0.6
    if screen == "CHEST" and token == "choose:open":
        return 2
    if screen == "SHOP_ROOM" and token == "choose:shop":
        return 2
    return None



# --- Fallbacks: autoplay should never stall on a screen the scorers above do not cover. ---

RARITY_VALUE = {"RARE": 3, "UNCOMMON": 2, "COMMON": 1, "SPECIAL": 1, "BASIC": 0, "CURSE": -5}
JUNK_TYPES = {"CURSE", "STATUS"}
EXIT_ORDER = ("proceed", "confirm", "leave", "return", "skip", "cancel")


def combat_card_value(card):
    """A deck-agnostic value for temporary picks and in-combat selections."""
    if not card or card.get("type") in JUNK_TYPES:
        return -5
    value = RARITY_VALUE.get(card.get("rarity"), 1) + .5 * card.get("upgrades", 0)
    if str(card.get("id", "")).startswith(("Strike_", "Defend_")):
        value -= 1
    if card.get("cost") == 0:
        value += .3
    return value


def deck_card_value(state, card):
    if not card or card.get("type") in JUNK_TYPES:
        return -5
    value = card_value(state, card) if card.get("id") else None
    return combat_card_value(card) if value is None else value


def as_choice(action, token, source_screen):
    choice = {"action": action["action"], "token": token or f'{source_screen.casefold()}:{action["action"]}'}
    if action.get("index") is not None:
        choice["index"] = action["index"]
    return choice


def selection_action(state, deck_aware=False):
    """Pick for HAND_SELECT, GRID and CARD_REWARD screens in or out of combat."""
    screen = state.get("screen_type")
    screen_state = state.get("screen_state", {})
    actions = [a for a in state.get("actions", []) if a["action"] != "use_potion"]
    chooses = [a for a in actions if a["action"] == "choose" and a.get("index") is not None]
    confirm = next((a for a in actions if a["action"] in {"confirm", "proceed"}), None)
    value = (lambda card: deck_card_value(state, card)) if deck_aware else combat_card_value

    def pick(action, cards):
        card = cards[action["index"]] if action["index"] < len(cards) else {}
        return as_choice(action, f'card:{card.get("id", action.get("label", "?"))}', screen)

    if screen == "HAND_SELECT":
        hand = screen_state.get("hand", [])
        selected = len(screen_state.get("selected", []))
        limit = screen_state.get("max_cards", 1)

        def card_at(action):
            return hand[action["index"]] if action["index"] < len(hand) else {}

        # Unknown purpose (discard, exhaust, retain, upgrade...): give up the least valuable cards.
        ranked = sorted(chooses, key=lambda a: value(card_at(a)))
        junk = [a for a in ranked if card_at(a).get("type") in JUNK_TYPES]
        if screen_state.get("can_pick_zero"):
            if junk and selected < limit:
                return pick(junk[0], hand)
            return as_choice(confirm, None, screen) if confirm else None
        if selected < limit and ranked:
            return pick(ranked[0], hand)
        return as_choice(confirm, None, screen) if confirm else None

    if screen == "GRID":
        cards = screen_state.get("cards", [])
        selected = len(screen_state.get("selected_cards", []))
        need = screen_state.get("num_cards", 1)
        if confirm and (screen_state.get("confirm_up") or selected >= need):
            return as_choice(confirm, None, screen)
        valid = [a for a in chooses if a["index"] < len(cards)]
        if not valid:
            return as_choice(confirm, None, screen) if confirm else None
        if screen_state.get("for_purge") or screen_state.get("for_transform"):
            removable = [a for a in valid if cards[a["index"]].get("id") not in
                         {"AscendersBane", "CurseOfTheBell", "Necronomicurse"}] or valid
            return pick(min(removable, key=lambda a: value(cards[a["index"]])), cards)
        return pick(max(valid, key=lambda a: value(cards[a["index"]])), cards)

    if screen == "CARD_REWARD":
        cards = screen_state.get("cards", [])
        valid = [a for a in chooses if a["index"] < len(cards)]
        if valid:
            best = max(valid, key=lambda a: value(cards[a["index"]]))
            if is_combat(state) or value(cards[best["index"]]) > 0:
                return pick(best, cards)
        exit_action = next((a for kind in ("skip", "cancel", "return", "leave") for a in actions
                            if a["action"] == kind), None)
        if exit_action:
            return as_choice(exit_action, "skip" if exit_action["action"] == "skip" else None, screen)
        return pick(valid[0], cards) if valid else None
    return None


def combat_selection_action(state):
    """Answer a selection left open in combat so the solver can take over again."""
    if state.get("screen_type") not in {"HAND_SELECT", "GRID", "CARD_REWARD"}:
        return None
    return selection_action(state)


def fallback_action(state):
    """Last-resort legal choice when no scorer covers the screen. Never uses potions."""
    if not state.get("ready_for_command") or state.get("screen_type") == "GAME_OVER":
        return None
    actions = [a for a in state.get("actions", []) if a["action"] != "use_potion"]
    if not actions:
        return None
    screen = state.get("screen_type", "NONE")
    if screen in {"HAND_SELECT", "GRID", "CARD_REWARD"}:
        choice = selection_action(state, deck_aware=not is_combat(state))
        if choice is not None:
            return choice
    best = None
    if screen == "EVENT":
        scored = []
        for option in candidates({**state, "actions": actions}):
            if option["action"] == "choose":
                score = event_score(state, option)
                if score is not None:
                    scored.append((score, option))
        best = max(scored, key=lambda item: item[0], default=None)
        if best is not None and best[0] >= 0:
            return best[1]
    for kind in EXIT_ORDER:
        action = next((a for a in actions if a["action"] == kind), None)
        if action is not None:
            return as_choice(action, None, screen)
    if best is not None:
        return best[1]
    chooses = [a for a in actions if a["action"] == "choose"]
    if chooses:
        return as_choice(chooses[0], f'choose:{str(chooses[0].get("label", "")).casefold()}', screen)
    return None
