"""Read explicitly offered actions from public sts-bench HTML reports."""

import json
import re
from local_policy import combat_keys, phase_keys, target_profile

RUN = re.compile(r"<run>(\w+) \(ascension \d+\) \| act \d+ floor (\d+) \| HP (\d+)/(\d+)")
CHOICES = re.compile(r"<choices>\n(.*?)\n</choices>", re.S)
COMBAT = re.compile(r"turn \d+ \| energy (\d+) \| block (\d+)")
HAND_CARD = re.compile(r"^hand\[(\d+)\] (.+?) \((?:-?\d+|X)\)")
STARTERS = {"Strike": "Strike_R", "Defend": "Defend_R", "Bash": "Bash"}


def bench_examples(paths):
    seen = set()
    for path in paths:
        files = sorted(path.glob("*.html")) if path.is_dir() else [path]
        for file in files:
            html = file.read_text(encoding="utf-8")
            data = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
            if data is None:
                continue
            report = json.loads(data[1])
            run = report["run"]
            if run["run_id"] in seen or (run["verdict"] != "VICTORY" and (run.get("floor_reached") or 0) < 33):
                continue
            seen.add(run["run_id"])
            for floor in report["floors"]:
                for move in floor["decisions"]:
                    state = next((event["text"] for event in move["events"] if event["kind"] == "state"), "")
                    result = bench_decision(state, move["screen"], move["command"] or "")
                    if result is not None:
                        area, keys, options, picked = result
                        yield area, f'bench:{run["seed"]}:{run["character"]}', keys, options, picked


def bench_decision(state, screen, command):
    metadata = RUN.search(state)
    if metadata is None:
        return None
    character, floor, hp, maximum = metadata.groups()
    if screen == "COMBAT":
        return bench_combat(state, character, int(floor), command)

    choice = re.fullmatch(r"choose (\d+)", command)
    menu = CHOICES.search(state)
    if choice is None or menu is None:
        return None
    picked = int(choice[1])
    labels = {int(index): label.casefold() for index, label in re.findall(r"^\[(\d+)\] (.+)$", menu[1], re.M)}
    if screen == "MAP":
        line = re.search(r"^next: (.+)$", state, re.M)
        if not line:
            return None
        symbols = {f"x={x}": f"room:{symbol}" for symbol, x in re.findall(r"([MER?$T]) \(x=(\d+)\)", line[1])}
        if any(label not in symbols for label in labels.values()):
            return None
        area = "route"
        tokens = {index: symbols[label] for index, label in labels.items()}
    elif screen in {"REST", "BOSS_REWARD", "EVENT"}:
        area = "event"
        event = re.search(r"^event: (.+)$", state, re.M) if screen == "EVENT" else None
        if screen == "EVENT" and not event:
            return None
        prefix = event[1].casefold() + ":" if event else "choose:"
        tokens = {index: prefix + label for index, label in labels.items()}
    else:
        return None
    if picked not in tokens or len(set(tokens.values())) < 2:
        return None
    base, stage = phase_keys(character, screen, int(floor))
    health = "low" if int(hp) * 2 < int(maximum) else "healthy"
    return area, (base, f"{stage}/{health}"), set(tokens.values()), tokens[picked]


def bench_combat(state, character, floor, command):
    combat = COMBAT.search(state)
    enemies = re.findall(r"^enemy\[(\d+)\] .+? (\d+)/\d+(?: block (\d+))? \| intent ([^\n;]+)", state, re.M)
    # Import the report's verifiable starter-card decisions against one enemy.
    if character != "IRONCLAD" or combat is None or len(enemies) != 1 or re.search(r"^you: ", state, re.M):
        return None
    target, hp, block, intent = enemies[0]
    attack = re.match(r"ATTACK\w* (\d+)x(\d+)", intent)
    if attack is None and (intent.startswith("ATTACK") or not intent.isupper() or intent in {"NONE", "UNKNOWN", "DEBUG"}):
        return None
    damage = int(attack[1]) * int(attack[2]) if attack else 0
    profile = target_profile(int(hp) + int(block or 0), attack is not None)
    options = {"end": "end_turn"}
    for line in state.splitlines():
        if not line.startswith("hand[") or "[unplayable]" in line:
            continue
        card = HAND_CARD.match(line)
        if card is None:
            return None
        index, card_name = card.groups()
        card_id = STARTERS.get(card_name.rstrip("+"))
        if card_id is None:
            return None
        needs_target = "[needs target]" in line
        command_prefix = f"play {int(index) + 1}"
        if needs_target:
            options[f"{command_prefix} {target}"] = f"card:{card_id}:{profile}"
        else:
            options[command_prefix] = f"card:{card_id}"
    if command not in options or len(set(options.values())) < 2:
        return None
    energy, player_block = map(int, combat.groups())
    base, _ = phase_keys(character, "NONE", floor)
    keys = combat_keys(base, True, damage, player_block, energy)
    return "combat", keys, set(options.values()), options[command]
