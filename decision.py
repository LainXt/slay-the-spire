"""Context and priorities for each part of an MCP-controlled run."""

from collections import Counter, deque
from functools import lru_cache


PRIORITIES = {
    "route": (
        "Compare reachable paths against the deck, HP, potions, gold, and act boss. Plan past the next room.",
        "Seek early fights when the deck needs card rewards. Take elites when the deck and resources can handle them.",
        "Look for a campfire before a dangerous fight if HP is low. Value shops when there is enough gold for a purchase that helps.",
    ),
    "deckbuilding": (
        "Identify what the current deck cannot handle yet: immediate damage, block, multi-enemy fights, or long-fight scaling.",
        "Evaluate each card against the next fights, energy, and existing synergies. Compare adding it with skipping when possible.",
        "Compare purchases, upgrades, and removals by how much they improve upcoming draws or fights. Consider the gold cost before buying.",
    ),
    "combat": (
        "Delegate this fight to the in-game engine solver using solve_combat. If a selection is already open at handoff, pause.",
    ),
    "event": (
        "Read the actual option text and compare the reward with the HP, gold, curses, or other costs it lists.",
        "Judge the trade using current resources, the deck, and the next dangerous fights. Prefer a reversible or low-cost choice when the outcome is unclear.",
    ),
}

SCREEN_PRIORITIES = {
    "REST": "Compare the recovery needed to survive the next fights with the value of an upgrade.",
    "COMBAT_REWARD": "Review unclaimed rewards before leaving. Open the card reward to evaluate the actual cards.",
    "BOSS_REWARD": "Evaluate each boss relic's downside with this deck, including how much it relies on potions, resting, or upgrades.",
    "CHEST": "If a key competes with a relic, consider the run's goal, keys already held, and later chances to obtain it.",
    "SHOP_ROOM": "Open the shop to see prices and items before deciding whether to spend.",
}


def is_combat(state):
    if state.get("screen_type") in {"GAME_OVER", "COMBAT_REWARD"}:
        return False
    return state.get("room_phase") == "COMBAT" or state.get("decision", {}).get("area") == "combat"


def decision_context(state, actions):
    screen = state["screen_type"]
    screen_state = state.get("screen_state", {})
    if is_combat(state):
        area = "combat"
        context = visible_attacks(state)
    elif screen == "MAP":
        area = "route"
        context = {"deck": deck_summary(state), "branches": route_branches(state, actions)}
    elif screen in {"CARD_REWARD", "SHOP_SCREEN", "GRID"}:
        area = "deckbuilding"
        context = {"deck": deck_summary(state)}
        if screen == "GRID":
            for flag, operation in (("for_purge", "remove"), ("for_upgrade", "upgrade"), ("for_transform", "transform")):
                if screen_state.get(flag):
                    context["operation"] = operation
                    break
    elif screen in {"EVENT", "REST", "CHEST", "BOSS_REWARD", "COMBAT_REWARD", "SHOP_ROOM"}:
        area = "event"
        context = {"deck": deck_summary(state)}
    else:
        return None

    priorities = list(PRIORITIES[area])
    if screen in SCREEN_PRIORITIES:
        priorities.insert(0, SCREEN_PRIORITIES[screen])
    return {"area": area, "priorities": priorities, "context": context}


def deck_summary(state):
    cards = state.get("deck")
    if cards is None:
        return None
    groups = Counter((card["id"], card["name"], card["type"], card["upgrades"], card.get("cost")) for card in cards)
    return {
        "size": len(cards),
        "types": dict(Counter(card["type"] for card in cards)),
        "cards": [
            {
                "id": card_id, "name": name, "type": card_type, "upgrades": upgrades, "copies": count,
                **({"cost": cost} if cost is not None else {}),
            }
            for (card_id, name, card_type, upgrades, cost), count in groups.items()
        ],
    }


ROOM_TYPES = {"E": "elite", "R": "campfire", "$": "shop", "M": "fight", "?": "event", "T": "treasure"}


def route_branches(state, actions):
    # CommunicationMod labels each available node with its column, or "boss".
    nodes = {(node["x"], node["y"]): node for node in state.get("map", [])}
    screen = state.get("screen_state", {})
    next_nodes = {f'x={node["x"]}': node for node in screen.get("next_nodes", [])}
    nodes.update({(node["x"], node["y"]): node for node in next_nodes.values()
                  if (node["x"], node["y"]) not in nodes})

    @lru_cache(None)
    def paths_at(x, y, remaining):
        node = nodes[x, y]
        symbol = node.get("symbol", "?")
        children = [(child["x"], child["y"]) for child in node.get("children", [])
                    if child["y"] > y and (child["x"], child["y"]) in nodes]
        if remaining == 1 or not children:
            return (symbol,)
        return tuple(sorted({symbol + path for child in children for path in paths_at(*child, remaining - 1)}))

    branches = []
    for action in actions:
        if action["action"] != "choose":
            continue
        label = action["label"]
        if label == "boss" and screen.get("boss_available"):
            branches.append({"index": action["index"], "boss": state.get("act_boss")})
        elif label in next_nodes:
            node = next_nodes[label]
            branches.append({
                "index": action["index"], "node": node,
                "nearest_rooms": nearest_rooms(node, nodes),
                "paths": paths_at(node["x"], node["y"], 8),
            })
    return branches


def nearest_rooms(start, nodes):
    """Count rooms along the shortest connection to each room type after this choice."""
    first = (start["x"], start["y"])
    pending = deque([(first, 1)])
    seen = {first}
    nearest = {}
    while pending:
        position, distance = pending.popleft()
        node = nodes.get(position, start if position == first else None)
        if node is None:
            continue
        room = ROOM_TYPES.get(node.get("symbol"))
        if room:
            nearest.setdefault(room, distance)
        if node.get("burning_elite"):
            nearest.setdefault("burning_elite", distance)
        for child in node.get("children", []):
            adjacent = (child["x"], child["y"])
            if adjacent not in seen:
                seen.add(adjacent)
                pending.append((adjacent, distance + 1))
    return nearest


def visible_attacks(state):
    damage = 0
    unknown_targets = []
    for index, monster in enumerate(state.get("combat_state", {}).get("monsters", [])):
        if monster["is_gone"] or monster["half_dead"]:
            continue
        intent = monster.get("intent")
        if intent in {None, "NONE", "UNKNOWN", "DEBUG"}:
            unknown_targets.append(index)
        elif intent.startswith("ATTACK"):
            per_hit = monster.get("move_adjusted_damage", -1)
            hits = monster.get("move_hits", 0)
            if per_hit >= 0 and hits > 0:
                damage += per_hit * hits
            else:
                unknown_targets.append(index)
    return {"visible_attack_damage_before_block": damage, "unknown_intent_targets": unknown_targets}
