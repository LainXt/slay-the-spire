"""Inference wrapper connecting a trained Route A RL checkpoint to local_policy.choose_action."""

from rl.encoder import encode_decision
from rl.model import OutOfCombatNet
from run_strategy import POTION_SHOP_VALUE, deck_counts, relic_ids, shop_score

RL_SCREENS = {"MAP", "CARD_REWARD", "SHOP_SCREEN", "REST", "BOSS_REWARD", "EVENT", "GRID"}
ACT4_HEART_POTIONS = frozenset({
    "FairyPotion", "GhostInAJar", "CultistPotion", "HeartOfIron", "DuplicationPotion",
    "GamblersBrew", "LiquidMemories", "Ancient Potion", "Dexterity Potion", "Strength Potion",
    "EssenceOfSteel", "DistilledChaos", "Swift Potion", "Energy Potion", "Block Potion",
    "EntropicBrew", "LiquidBronze", "SpeedPotion", "SteroidPotion",
})


def _is_blocked_shop_potion(state, option):
    """Buying a shop potion with no empty Potion Slot causes CommunicationMod to stall."""
    if state.get("screen_type") != "SHOP_SCREEN" or option.get("action") != "choose":
        return False
    potions = state.get("potions") or ()
    if not potions or any(p.get("id") == "Potion Slot" for p in potions):
        return False
    name = option.get("token", "").removeprefix("choose:").casefold()
    shop_potions = (state.get("screen_state") or {}).get("potions") or ()
    return any(str(p.get("name", "")).casefold() == name for p in shop_potions)


def _is_eligible_option(state, option):
    """Keep only strategic choices matching the training action space; drop UI back buttons."""
    action = option.get("action")
    if action == "use_potion":
        return False
    screen = state.get("screen_type")
    if screen == "MAP":
        return action == "choose"
    if screen == "SHOP_SCREEN":
        if _is_blocked_shop_potion(state, option):
            return False
        return action in {"choose", "leave", "return", "cancel"}
    if screen == "CARD_REWARD":
        return action == "choose" or option.get("token") == "skip"
    if screen == "GRID":
        return action in {"choose", "confirm", "proceed"}
    if screen == "BOSS_REWARD":
        return action in {"choose", "skip", "proceed"}
    if screen == "REST":
        return action in {"choose", "proceed"}
    if screen == "EVENT":
        return action in {"choose", "leave", "proceed"}
    return action not in {"return", "cancel"}


def apply_policy_guardrails(state, eligible):
    """Apply hard strategic guardrails shared identically by training rollouts and live inference.

    Returns `(forced_option, filtered_options)`. If `forced_option` is not None, take it directly.
    """
    screen = state.get("screen_type")
    relics = relic_ids(state)

    # 1. Campfire: avoid wasteful resting when healthy; keep smith/lift/dig/toke instead.
    if screen == "REST" and any(o.get("token") == "choose:rest" for o in eligible):
        floor = state.get("floor", 0)
        before_boss = floor in {15, 32, 49, 53}
        max_hp = max(1, state.get("max_hp", 1))
        eff_hp = state.get("current_hp", 0) + (25 if (floor in {15, 32, 49} and "Pantograph" in relics) else 0)
        eff_ratio = min(1.0, eff_hp / max_hp)
        threshold = 0.80 if floor == 53 else (0.72 if before_boss else 0.65)
        if eff_ratio >= threshold:
            non_rest = [o for o in eligible if o.get("token") != "choose:rest"]
            if len(non_rest) == 1:
                return non_rest[0], non_rest
            if non_rest:
                eligible = non_rest

    # 2. Boss relic trap guard (Snecko+Pyramid lock, Act 1 Busted Crown, Corruption/Branch+Choker).
    if screen == "BOSS_REWARD":
        offered = (state.get("screen_state") or {}).get("relics") or ()
        deck = deck_counts(state)
        bad_indices = set()
        for idx, relic in enumerate(offered):
            rid = relic.get("id")
            if (rid == "Runic Pyramid" and "Snecko Eye" in relics) or (rid == "Snecko Eye" and "Runic Pyramid" in relics):
                bad_indices.add(idx)
            if rid == "Busted Crown" and state.get("act", 1) == 1:
                bad_indices.add(idx)
            if rid == "Velvet Choker" and (deck["Corruption"] > 0 or "Dead Branch" in relics):
                bad_indices.add(idx)
        if bad_indices:
            safe = [o for o in eligible if o.get("action") != "choose" or o.get("index") not in bad_indices]
            if any(o.get("action") == "choose" for o in safe):
                if len(safe) == 1:
                    return safe[0], safe
                eligible = safe

    # 3. Act 4 final shop (Floor 54): leftover gold has zero value! Spend it on the best Heart potion,
    #    relic, card, or Curse/Strike removal instead of leaving with unspent gold.
    if screen == "SHOP_SCREEN" and state.get("act") == 4:
        has_slot = any(p.get("id") == "Potion Slot" for p in state.get("potions", ()))
        if has_slot:
            gold = state.get("gold", 0)
            shop_pots = (state.get("screen_state") or {}).get("potions") or ()
            best_pot = None
            best_val = 0.0
            for option in eligible:
                if option.get("action") != "choose":
                    continue
                name = option.get("token", "").removeprefix("choose:").casefold()
                for sp in shop_pots:
                    if (
                        str(sp.get("name", "")).casefold() == name
                        and sp.get("price", 9999) <= gold
                        and sp.get("id") in ACT4_HEART_POTIONS
                    ):
                        val = POTION_SHOP_VALUE.get(sp["id"], 1.5)
                        if val > best_val:
                            best_val = val
                            best_pot = option
            if best_pot is not None:
                return best_pot, eligible
        best_opt = None
        best_sc = 0.6
        for option in eligible:
            if option.get("action") != "choose":
                continue
            sc = shop_score(state, option)
            if sc is not None and sc > best_sc:
                best_sc = sc
                best_opt = option
        if best_opt is not None:
            return best_opt, eligible

    return None, eligible


class RLPolicy:
    """Loaded Entity-Attention out-of-combat policy ready for live game inference."""

    def __init__(self, model, device="cpu", meta=None):
        self.model = model
        self.device = device
        self.meta = meta or {}

    def choose(self, state, options, heart_model=None, deterministic=True):
        trained_char = self.meta.get("character")
        if trained_char and state.get("class") and state["class"] != trained_char:
            return None
        if state.get("screen_type") not in RL_SCREENS:
            return None
        eligible = [o for o in options if _is_eligible_option(state, o)]
        if len(eligible) < 2:
            return None
        forced, eligible = apply_policy_guardrails(state, eligible)
        if forced is not None:
            return forced
        if len(eligible) < 2:
            return eligible[0] if eligible else None
        encoded = encode_decision(state, eligible, heart_model=heart_model)
        idx, _, _ = self.model.select_action(encoded, deterministic=deterministic, device=self.device)
        if 0 <= idx < len(eligible):
            return eligible[idx]
        return None


def load_rl_policy(path, device="cpu"):
    if path is None:
        return None
    model, meta = OutOfCombatNet.load_checkpoint(path, device=device)
    return RLPolicy(model, device=device, meta=meta)
