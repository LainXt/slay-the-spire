"""Train and apply contextual preferences from sourced expert examples."""

import json
from collections import Counter, defaultdict
from urllib.parse import urlparse


EXPERT_FILE = "expert.json"
MODES = {"SL", "NoSL", "unspecified"}
EVIDENCE = {"advice", "observed"}
CHARACTERS = {"IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER"}
AREAS = {"route", "deckbuilding", "combat", "event"}
FEATURES = {
    "act", "floor", "gold", "current_hp", "max_hp", "hp_pct", "missing_hp", "deck_size",
    "deck_cards", "relics", "potions", "turn", "energy", "incoming", "event_id",
    "hand_cards", "hand_size", "draw_pile_size", "ascension_level", "shop_purge_cost",
    "operation", "campfire_distance", "elite_distance", "shop_distance", "fight_distance",
}


def state_features(state):
    facts = {key: state[key] for key in ("act", "floor", "gold", "current_hp", "max_hp", "ascension_level") if key in state}
    max_hp = state.get("max_hp", 0)
    if max_hp and "current_hp" in facts:
        facts["hp_pct"] = facts["current_hp"] * 100 // max_hp
        facts["missing_hp"] = max_hp - facts["current_hp"]
    screen = state.get("screen_state", {})
    for key, field in (("event_id", "event_id"), ("shop_purge_cost", "purge_cost")):
        if field in screen:
            facts[key] = screen[field]
    for key in ("relics", "potions"):
        if key in state:
            facts[key] = [item["id"] for item in state[key]]

    context = state.get("decision", {}).get("context", {})
    deck = context.get("deck")
    if deck is not None:
        facts["deck_size"] = deck["size"]
        facts["deck_cards"] = [card["id"] for card in deck["cards"] for _ in range(card["copies"])]
    elif "deck_card_ids" in state:
        facts["deck_cards"] = state["deck_card_ids"]
        facts["deck_size"] = len(state["deck_card_ids"])
    if "operation" in context:
        facts["operation"] = context["operation"]
    if "visible_attack_damage_before_block" in context and not context.get("unknown_intent_targets"):
        facts["incoming"] = context["visible_attack_damage_before_block"]
    for room in ("campfire", "elite", "shop", "fight"):
        distances = [b["nearest_rooms"][room] for b in context.get("branches", []) if room in b.get("nearest_rooms", {})]
        if distances:
            facts[f"{room}_distance"] = min(distances)

    combat = state.get("combat", {})
    if "turn" in combat:
        facts["turn"] = combat["turn"]
    if "energy" in combat.get("player", {}):
        facts["energy"] = combat["player"]["energy"]
    if "hand" in combat:
        facts["hand_cards"] = [card["id"] for card in combat["hand"]]
        facts["hand_size"] = len(combat["hand"])
    if "draw_pile" in combat.get("pile_sizes", {}):
        facts["draw_pile_size"] = combat["pile_sizes"]["draw_pile"]
    return facts


def matches(facts, conditions):
    for key, expected in conditions.items():
        if key not in facts:
            return False
        value = facts[key]
        if not isinstance(expected, dict):
            if value != expected:
                return False
        elif isinstance(value, list):
            if not set(expected.get("all", ())).issubset(value) or not set(expected.get("none", ())).isdisjoint(value):
                return False
            if "contains" in expected and value.count(expected["contains"]) < expected.get("count_min", 1):
                return False
            if not set(expected) & {"all", "none", "contains"}:
                return False
        elif set(expected) & {"all", "none", "contains"}:
            return False
        elif not isinstance(value, (int, float)) or not expected.get("min", value) <= value <= expected.get("max", value):
            return False
    return True


def validate_conditions(conditions):
    if not isinstance(conditions, dict) or not conditions or set(conditions) - FEATURES:
        raise ValueError("expected supported, nonempty when conditions")
    for condition in conditions.values():
        if type(condition) in {str, int, float, bool}:
            continue
        if not isinstance(condition, dict) or not condition:
            raise ValueError("invalid condition")
        keys = set(condition)
        if keys <= {"min", "max"} and all(type(value) in {int, float} for value in condition.values()):
            if condition.get("min", float("-inf")) <= condition.get("max", float("inf")):
                continue
        if keys in ({"contains"}, {"contains", "count_min"}) and isinstance(condition["contains"], str):
            count = condition.get("count_min", 1)
            if type(count) is int and count > 0:
                continue
        if keys <= {"all", "none"}:
            if all(isinstance(values, list) and values and all(isinstance(v, str) for v in values)
                   for values in condition.values()):
                continue
        raise ValueError(f"invalid condition: {condition}")


def read_examples(paths):
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    validate_example(row)
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
                identity = json.dumps({key: row[key] for key in (
                    "character", "area", "screen", "mode", "source", "group", "when", "options", "picked",
                )}, sort_keys=True)
                if identity not in seen:
                    seen.add(identity)
                    yield row


def validate_example(row):
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    if (row["character"] not in CHARACTERS or row["area"] not in AREAS or row["mode"] not in MODES
            or row["evidence"] not in EVIDENCE):
        raise ValueError("invalid character, area, game mode, or evidence")
    for field in ("screen", "group", "source", "reason"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"expected a nonempty {field}")
    url = urlparse(row["source"])
    if url.scheme not in {"http", "https"} or not url.netloc:
        raise ValueError("expected a source URL")
    if row["evidence"] == "observed":
        timestamp = row.get("timestamp")
        if not ((type(timestamp) in {int, float} and timestamp >= 0)
                or (isinstance(timestamp, str) and timestamp.strip())):
            raise ValueError("observed video decisions need a timestamp")
    validate_conditions(row["when"])
    options = row["options"]
    if (not isinstance(options, list) or not all(isinstance(v, str) and v for v in options)
            or len(set(options)) != len(options) or len(options) < 2 or row["picked"] not in options):
        raise ValueError("expected two or more distinct options containing the picked token")


def fit_expert(examples):
    groups = defaultdict(set)
    for row in examples:
        conditions = json.dumps(row["when"], ensure_ascii=False, sort_keys=True)
        for other in row["options"]:
            if other != row["picked"]:
                key = (row["character"], row["area"], row["screen"], row["mode"], conditions, row["picked"], other)
                groups[key].add((row["source"], row["group"]))
    return [
        {"character": character, "area": area, "screen": screen, "mode": mode,
         "when": json.loads(conditions), "winner": winner, "other": other, "support": len(sources)}
        for (character, area, screen, mode, conditions, winner, other), sources in sorted(groups.items())
    ]


def comparison_votes(rules, character, area, screen, facts, tokens, modes):
    votes = Counter()
    for rule in rules:
        if ((rule["character"], rule["area"], rule["screen"]) != (character, area, screen)
                or rule["mode"] not in modes or rule["winner"] not in tokens or rule["other"] not in tokens
                or not matches(facts, rule["when"])):
            continue
        winner, other = rule["winner"], rule["other"]
        votes[winner, other] += rule["support"]
        votes[other, winner] -= rule["support"]
    return votes


def preferred_token(votes, tokens, baseline=None):
    if baseline is None:
        winners = [token for token in tokens if all(votes[token, other] > 0 for other in tokens - {token})]
    else:
        winners = [token for token in tokens if votes[token, baseline] > 0
                   and all(votes[token, other] >= 0 for other in tokens - {token})]
    return winners[0] if len(tokens) > 1 and len(winners) == 1 else None


def load_expert(directory, mode):
    modes = {"nosl": {"NoSL"}, "sl": {"SL"}, "all": MODES, "off": set()}[mode]
    path = directory / EXPERT_FILE
    if not modes or not path.exists():
        return [], modes
    model = json.loads(path.read_text(encoding="utf-8"))
    if model.get("version") != 1:
        raise ValueError(f"Incompatible expert policy file: {path}")
    return model["comparisons"], modes


def evaluate_expert(examples):
    """Measure transfer between independent sources, including abstentions."""
    report = {"sources": len({row["source"] for row in examples}), "total": 0, "scored": 0, "correct": 0}
    for source in sorted({row["source"] for row in examples}):
        held_out = [row for row in examples if row["source"] == source]
        rules = fit_expert(row for row in examples if row["source"] != source)
        for row in held_out:
            # Only use exact slice values. An interval does not establish a concrete held-out game state.
            facts = {key: value for key, value in row["when"].items() if not isinstance(value, dict)}
            tokens = set(row["options"])
            votes = comparison_votes(rules, row["character"], row["area"], row["screen"], facts, tokens, {row["mode"]})
            pick = preferred_token(votes, tokens)
            report["total"] += 1
            if pick is not None:
                report["scored"] += 1
                report["correct"] += pick == row["picked"]
    return report
