"""Inference wrapper connecting a trained Route A RL checkpoint to local_policy.choose_action."""

from rl.encoder import encode_decision
from rl.model import OutOfCombatNet

RL_SCREENS = {"MAP", "CARD_REWARD", "SHOP_SCREEN", "REST", "BOSS_REWARD", "EVENT", "GRID"}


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


class RLPolicy:
    """Loaded Entity-Attention out-of-combat policy ready for live game inference."""

    def __init__(self, model, device="cpu", meta=None):
        self.model = model
        self.device = device
        self.meta = meta or {}

    def choose(self, state, options, heart_model=None, deterministic=True):
        if state.get("screen_type") not in RL_SCREENS:
            return None
        eligible = [o for o in options if _is_eligible_option(state, o)]
        if len(eligible) < 2:
            return None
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
