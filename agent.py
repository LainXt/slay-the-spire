"""Play a new A20 Ironclad run with Apotheosis, or control the experimental local bridge."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic, sleep
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4
import zipfile

from combat_policy import choose_combat_action, should_escalate_to_solver
from decision import is_combat
from engine_combat import DEFAULT_ENGINE_PORT, CombatStopped, EngineCombat, EngineError
from expert_policy import load_expert
from game_bridge import CLIENT_HEADER, DEFAULT_PORT, HOST, REPLY_TIMEOUT
from local_policy import ACTION_FIELDS, DEFAULT_POLICY_DIR, choose_action, combat_selection_action, fallback_action, load_policies


class ClientError(Exception):
    pass


class Client:
    def __init__(self, port, record=None, allow_combat=False):
        self.base = f"http://{HOST}:{port}"
        self.opener = build_opener(ProxyHandler({}))
        self.record = record
        self.allow_combat = allow_combat

    def request(self, path, payload=None):
        headers = {}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers = {"Content-Type": "application/json", CLIENT_HEADER: "1"}
        request = Request(self.base + path, data=data, headers=headers)
        try:
            with self.opener.open(request, timeout=2 * REPLY_TIMEOUT + 3) as response:
                return json.load(response)
        except HTTPError as error:
            with error:
                try:
                    message = json.load(error)["error"]
                except (KeyError, TypeError, ValueError):
                    message = f"Bridge returned HTTP {error.code}."
            raise ClientError(message) from error
        except (URLError, TimeoutError) as error:
            raise ClientError(f"Bridge unavailable at {self.base}. Check CommunicationMod and the port.") from error

    def get_state(self, full=False):
        params = []
        if full:
            params.append("full=1")
        if self.allow_combat:
            params.append("combat=1")
        suffix = ("?" + "&".join(params)) if params else ""
        return self.request("/state" + suffix)

    def start(self, character, ascension, seed=None):
        return self.request("/start", {"character": character, "ascension": ascension, "seed": seed})

    def act(self, state_id, action, index=None, target=None):
        payload = {
            "state_id": state_id, "action": action, "index": index, "target": target,
        }
        if self.allow_combat:
            payload["allow_combat"] = True
        if self.record is None:
            return self.request("/action", payload)

        state = self.get_state(full=True)
        if state["state_id"] != state_id:
            raise ClientError("This state has expired. Read the latest state.")
        if not state["in_game"]:
            return self.request("/action", payload)
        raw = state.pop("raw")["game_state"]
        episode = f'{raw.get("seed", state_id.rsplit("-", 1)[0])}:{state["class"]}'
        record = {"episode": episode, "state": state, "action": payload}
        self.record.parent.mkdir(parents=True, exist_ok=True)
        with self.record.open("a", encoding="utf-8") as stream:
            result = self.request("/action", payload)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        return result


def card_reward_indices(state):
    if state.get("screen_type") != "COMBAT_REWARD":
        return []
    rewards = state.get("screen_state", {}).get("rewards", [])
    return [action["index"] for action in state["actions"]
            if action["action"] == "choose" and (action["label"].casefold() == "card"
                or (action["index"] < len(rewards) and rewards[action["index"]].get("reward_type") == "CARD"))]


def autoplay(client, models, limit, stop_on_reward, expert=None, combat_engine=None, trace=None, unattended=False, rl_policy=None, combat_backend="engine", combat_net=None):
    if combat_backend in {"engine", "hybrid"} and combat_engine is None:
        combat_engine = EngineCombat()
    state = client.get_state()
    attempt = uuid4().hex

    def log(kind, before, **fields):
        if trace is None:
            return
        episode = f'{before.get("seed", attempt)}:{before.get("class", "unknown")}'
        row = {"kind": kind, "attempt": attempt, "episode": episode, "state": before, **fields}
        trace.parent.mkdir(parents=True, exist_ok=True)
        with trace.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    idle_since = monotonic()
    steps = 0
    ignored_cards = set()
    open_reward = None
    finished_shop = None
    stalled = None
    combat_history = []
    act_retries = 0
    hybrid_fallback_floor = None
    while steps < limit:
        screen = state.get("screen_type")
        if not state["in_game"] or screen == "GAME_OVER" or (stop_on_reward and screen == "COMBAT_REWARD"):
            break
        if not state["ready_for_command"]:
            if monotonic() - idle_since >= REPLY_TIMEOUT:
                if unattended:
                    stalled = f"busy: {screen}"
                    break
                print("Game stayed busy. Autoplay paused.")
                break
            sleep(.3)
            state = client.get_state()
            continue
        if is_combat(state):
            use_local_step = combat_backend == "local"
            escalate_reason = None
            if combat_backend == "hybrid":
                if hybrid_fallback_floor == state.get("floor"):
                    use_local_step = True
                else:
                    escalate, escalate_reason = should_escalate_to_solver(state)
                    use_local_step = not escalate
            if use_local_step:
                selected_combat = choose_combat_action(state, combat_net=combat_net)
                if selected_combat is None:
                    if not state.get("actions"):
                        if monotonic() - idle_since >= REPLY_TIMEOUT:
                            if unattended:
                                stalled = f"combat_idle: {screen}"
                                break
                            print(f"No combat actions on {screen} for {REPLY_TIMEOUT}s. Autoplay paused.", flush=True)
                            break
                        sleep(.25)
                        state = client.get_state()
                        continue
                    stalled = f"combat_decision: {screen}"
                    if unattended:
                        break
                    print(f"No local combat choice on {screen}. Autoplay paused.", flush=True)
                    break
                choice, source = selected_combat
                payload = {field: choice[field] for field in ACTION_FIELDS if field in choice}
                hp_before = state.get("current_hp")
                try:
                    next_state = client.act(state["state_id"], **payload)
                except ClientError as error:
                    msg = str(error).lower()
                    if act_retries < 2 and any(k in msg for k in ("too long", "expired", "changed")):
                        act_retries += 1
                        state = client.get_state()
                        idle_since = monotonic()
                        continue
                    raise
                act_retries = 0
                steps += 1
                print(f'{steps}. Floor {state.get("floor", 0)} | {source} | {choice["token"]}', flush=True)
                log("choice", state, action=payload, token=choice["token"], source=source)
                if not is_combat(next_state):
                    hp_after = next_state.get("current_hp")
                    if isinstance(hp_before, (int, float)) and isinstance(hp_after, (int, float)):
                        combat_history.append({
                            "act": state.get("act", 1),
                            "floor": state.get("floor", 0),
                            "room_type": state.get("room_type"),
                            "hp_loss": max(0, hp_before - hp_after),
                        })
                state = next_state
                idle_since = monotonic()
                continue
            tag = f"hybrid->engine ({escalate_reason})" if combat_backend == "hybrid" else "engine"
            print(f'{steps + 1}. Floor {state["floor"]} | {tag} | combat handoff', flush=True)
            started = monotonic()
            try:
                following = solve_fight(client, state, combat_engine)
            except (ClientError, EngineError) as error:
                if combat_backend == "hybrid":
                    print(
                        f'   Floor {state["floor"]} | hybrid | solver unavailable/stopped ({error}); falling back to local combat AI.',
                        flush=True,
                    )
                    hybrid_fallback_floor = state.get("floor")
                    state = client.get_state()
                    idle_since = monotonic()
                    continue
                log("combat_pause", state, error=str(error), seconds=round(monotonic() - started, 2))
                if state.get("seed") is None or not state.get("class"):
                    raise
                if unattended:
                    stalled = f"combat: {error}"
                    break
                print(f"Combat paused: {error} Waiting for this run to return to a non-combat screen.", flush=True)
                following = wait_for_run_decision(client, state)
                log("resume", following, paused_floor=state["floor"])
            else:
                hp_before = state.get("current_hp")
                hp_after = following.get("current_hp")
                if isinstance(hp_before, (int, float)) and isinstance(hp_after, (int, float)):
                    combat_history.append({
                        "act": state.get("act", 1),
                        "floor": state.get("floor", 0),
                        "room_type": state.get("room_type"),
                        "hp_loss": max(0, hp_before - hp_after),
                    })
                log("fight", state, seconds=round(monotonic() - started, 2),
                    hp_after=hp_after, screen_after=following.get("screen_type"))
            state = following
            steps += 1
            idle_since = monotonic()
            continue
        reward_indices = card_reward_indices(state)
        ignored_indices = {index for ordinal, index in enumerate(reward_indices) if ordinal in ignored_cards}
        decision_state = state
        if screen == "SHOP_ROOM" and finished_shop == state.get("floor") and any(
                action["action"] == "proceed" for action in state["actions"]):
            decision_state = {**state, "actions": [a for a in state["actions"] if a["action"] == "proceed"]}
        if ignored_indices:
            decision_state = {**decision_state, "actions": [action for action in decision_state["actions"]
                              if action["action"] != "choose" or action["index"] not in ignored_indices]}
        if combat_history and isinstance(decision_state.get("decision"), dict):
            decision = decision_state["decision"]
            context = {**(decision.get("context") or {}), "combat_history": list(combat_history)}
            decision_state = {**decision_state, "decision": {**decision, "context": context}}
        selected = (
            choose_action(decision_state, models, expert, rl_policy=rl_policy)
            if rl_policy is not None
            else choose_action(decision_state, models, expert)
        )
        if selected is None:
            fallback = fallback_action(decision_state)
            if fallback is not None:
                selected = fallback, "fallback"
        if selected is None:
            if not decision_state.get("actions"):
                # Transitional screen without commands: keep polling instead of announcing a pause.
                if monotonic() - idle_since >= REPLY_TIMEOUT:
                    if unattended:
                        log("decision_pause", decision_state)
                        stalled = f"decision: {screen}"
                        break
                    print(f"No actions on {screen} for {REPLY_TIMEOUT}s. Waiting for the player to advance.", flush=True)
                    if state.get("seed") is None or not state.get("class"):
                        break
                    state = wait_for_run_decision(client, state, after_manual_choice=True)
                    idle_since = monotonic()
                    continue
                sleep(.3)
                state = client.get_state()
                continue
            log("decision_pause", decision_state)
            if unattended:
                stalled = f"decision: {screen}"
                break
            print(f"No supported local choice on {screen}. Waiting for the player to advance.", flush=True)
            if state.get("seed") is None or not state.get("class"):
                break
            state = wait_for_run_decision(client, state, after_manual_choice=True)
            idle_since = monotonic()
            continue
        choice, source = selected
        payload = {field: choice[field] for field in ACTION_FIELDS if field in choice}
        try:
            next_state = client.act(state["state_id"], **payload)
        except ClientError as error:
            msg = str(error).lower()
            if act_retries < 2 and any(k in msg for k in ("too long", "expired", "changed")):
                act_retries += 1
                print(f"Transient action error ({error}); refreshing state ({act_retries}/2)...", flush=True)
                state = client.get_state()
                idle_since = monotonic()
                continue
            raise
        act_retries = 0
        log("choice", decision_state, action=payload, token=choice["token"], source=source)
        steps += 1
        print(f'{steps}. Floor {state.get("floor", 0)} | {source} | {choice["token"]}', flush=True)
        next_screen = next_state.get("screen_type")
        if screen == "SHOP_SCREEN" and next_screen == "SHOP_ROOM":
            finished_shop = state["floor"]
        if (screen == "COMBAT_REWARD" and next_screen == "CARD_REWARD"
                and choice["action"] == "choose" and choice["index"] in reward_indices):
            open_reward = (reward_indices.index(choice["index"]), len(reward_indices))
        elif screen == "CARD_REWARD" and next_screen == "COMBAT_REWARD":
            remaining = len(card_reward_indices(next_state))
            ordinal, before = open_reward or (0, remaining)
            # CommunicationMod's skip closes the picker. Some versions leave
            # that card reward in the previous screen, where it can be reopened.
            if choice["token"] == "skip" and before == remaining and ordinal < remaining:
                ignored_cards.add(ordinal)
            elif remaining < before:
                ignored_cards = {i - (i > ordinal) for i in ignored_cards if i != ordinal}
            open_reward = None
        elif next_screen not in {"COMBAT_REWARD", "CARD_REWARD"} or next_state.get("floor") != state.get("floor"):
            ignored_cards.clear()
            open_reward = None
        if {key: value for key, value in next_state.items() if key != "state_id"} == {
            key: value for key, value in state.items() if key != "state_id"
        }:
            if unattended:
                stalled = f"no_change: {screen}"
                break
            print("No state change. Autoplay paused.")
            break
        state = next_state
        idle_since = monotonic()
    result = {"steps": steps, "floor": state.get("floor"), "screen_type": state.get("screen_type")}
    if state.get("screen_type") == "GAME_OVER" and "victory" in state.get("screen_state", {}):
        result["victory"] = state["screen_state"]["victory"]
        result["a20_heart_victory"] = (result["victory"] is True and state.get("ascension_level") == 20
                                       and state.get("act") == 4)
    if stalled is not None:
        result["stalled"] = stalled
    log("stop", state, result=result)
    return result


def solve_fight(client, state, engine, max_handoffs=12, max_selections=20):
    """Run the solver until the fight ends.

    The solver's time-limited search can return a partial route ("route finished, does not
    mean the fight is lost"). It then disarms with the fight still running. Hand the fight
    back again, answering any selection screen left open, until the room settles.
    """
    if not state.get("ready_for_command") or not is_combat(state):
        raise ClientError("The current state is not a ready combat.")
    floor = state["floor"]
    handoffs = selections = stuck = 0
    last_print = None
    while True:
        if not is_combat(state) or state.get("floor") != floor:
            return state
        toolbox = (state["screen_type"] == "CARD_REWARD" and state.get("room_phase") == "COMBAT"
                   and any(r.get("id") == "Toolbox" for r in state.get("relics", ()))
                   and handoffs == 0)
        if state["screen_type"] != "NONE" and not toolbox:
            choice = combat_selection_action(state)
            if choice is None or selections >= max_selections:
                raise ClientError(f'The solver cannot start with {state["screen_type"]} open. Combat paused.')
            selections += 1
            payload = {field: choice[field] for field in ACTION_FIELDS if field in choice}
            print(f'   Floor {floor} | fallback | {state["screen_type"]} {choice["token"]}', flush=True)
            state = client.act(state["state_id"], **payload)
            state = wait_for_combat_settle(client, floor, state)
            continue
        if handoffs >= max_handoffs:
            raise ClientError(f"The solver stopped {handoffs} times without finishing the fight. Autoplay paused.")
        handoffs += 1
        before = combat_fingerprint(state)
        try:
            engine.run_fight(floor)
        except CombatStopped:
            pass
        except EngineError:
            # The fight may have ended between the solver's last move and our request.
            current = wait_for_combat_settle(client, floor, timeout=3)
            if not is_combat(current) or current.get("floor") != floor:
                return current
            raise
        else:
            return wait_for_combat_exit(client, floor)
        state = wait_for_combat_settle(client, floor)
        if is_combat(state) and state.get("floor") == floor:
            stuck = stuck + 1 if combat_fingerprint(state) == before else 0
            if stuck >= 2:
                raise ClientError("The solver stopped twice without making a move. Autoplay paused.")
            if last_print != handoffs:
                print(f'   Floor {floor} | engine | route ended mid-fight, solving again ({handoffs})', flush=True)
                last_print = handoffs


def combat_fingerprint(state):
    combat = state.get("combat") or {}
    player = combat.get("player") or {}
    return (state.get("screen_type"), combat.get("turn"), player.get("current_hp"), player.get("block"),
            player.get("energy"), tuple(card.get("uuid") or card.get("id") for card in combat.get("hand", ())),
            tuple((m.get("current_hp"), m.get("block")) for m in combat.get("monsters", ())))


def combat_finished(state, floor):
    if state.get("floor") != floor:
        return True
    if state.get("screen_type") in {"GAME_OVER", "COMBAT_REWARD", "MAP"}:
        return True
    return not is_combat(state) and state.get("screen_type") not in {None, "NONE"}


def wait_for_combat_settle(client, floor, current=None, timeout=REPLY_TIMEOUT):
    """Wait until the fight is over, or the same ready combat state is seen twice in a row."""
    deadline = monotonic() + timeout
    previous = None
    while True:
        if current is None:
            current = client.get_state()
        if combat_finished(current, floor):
            return current
        if current.get("ready_for_command") and is_combat(current):
            if previous is not None and previous.get("state_id") == current.get("state_id"):
                return current
            previous = current
        else:
            previous = None
        if monotonic() >= deadline:
            if current.get("ready_for_command") and is_combat(current):
                return current
            raise ClientError("The solver stopped, but the fight has not exited. Autoplay paused.")
        sleep(.4)
        current = None


def wait_for_combat_exit(client, floor, require_result=False):
    deadline = monotonic() + REPLY_TIMEOUT
    while True:
        current = client.get_state()
        in_combat = is_combat(current)
        if require_result:
            if current.get("floor") == floor and current.get("screen_type") in {"GAME_OVER", "COMBAT_REWARD"}:
                return current
        elif current.get("floor") != floor or not in_combat:
            return current
        if monotonic() >= deadline:
            raise ClientError("The solver stopped, but the fight has not exited. Autoplay paused.")
        sleep(.25)


def wait_for_run_decision(client, previous, after_manual_choice=False):
    while True:
        try:
            state = client.get_state()
        except ClientError:
            # A game restart temporarily disconnects the bridge.
            sleep(2)
            continue
        if state.get("in_game"):
            if (state.get("seed"), state.get("class")) != (previous["seed"], previous["class"]):
                raise ClientError("A different run was opened. Autoplay stopped.")
            if state.get("screen_type") == "GAME_OVER":
                return state
            if state.get("ready_for_command"):
                if after_manual_choice:
                    if state.get("state_id") != previous.get("state_id"):
                        return state
                elif not is_combat(state) and state.get("decision", {}).get("area") in {"deckbuilding", "event", "route"}:
                    return state
        sleep(1)


def make_mcp(client):
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError
    from pydantic import StrictInt

    server = FastMCP(
        "Slay the Spire 1",
        instructions=(
            "Read get_state before acting. Only submit entries from actions, using the exact state_id "
            "and zero-based indices shown. For combat call solve_combat with the current state_id. Use decision.area, its priorities, and context to evaluate "
            "the current choice. Each action returns a new snapshot with the decision area for that screen. The player starts "
            "or loads the run in the game. If the game isn't ready, check again after a short wait. "
            "Ask the player for help if the game stays busy or the current screen has no supported action."
        ),
    )

    @server.tool()
    def get_state(full: bool = False) -> dict[str, Any]:
        """Read current choices, legal actions, and decision context for route, deckbuilding, combat, or events. Use full for raw game data."""
        try:
            return client.get_state(full)
        except ClientError as error:
            raise ToolError(str(error)) from error

    @server.tool()
    def solve_combat(state_id: str) -> dict[str, Any]:
        """Delegate the current fight to the in-game calculator and return the resulting game state."""
        try:
            state = client.get_state()
            if state["state_id"] != state_id:
                raise ClientError("This state has expired. Read the latest state.")
            return solve_fight(client, state, EngineCombat())
        except (ClientError, EngineError) as error:
            raise ToolError(str(error)) from error

    @server.tool()
    def act(state_id: str, action: str, index: StrictInt | None = None, target: StrictInt | None = None) -> dict[str, Any]:
        """Execute one entry from actions and return the next stable snapshot. Use a target from target_indices if listed."""
        try:
            return client.act(state_id, action, index, target)
        except ClientError as error:
            raise ToolError(str(error)) from error

    @server.prompt()
    def play_current_run() -> str:
        """Play the active single-player run using the live game state."""
        return (
            "Play the current Slay the Spire 1 run. First read get_state and follow the guidance in "
            "decision when present. For route, compare reachable paths and upcoming threats. For "
            "deckbuilding, compare the current deck with the available changes and skip option. "
            "In combat, call solve_combat with the current state_id and wait for its result. "
            "For events, weigh the actual costs and rewards shown. Outside combat, call act with the current state_id "
            "and one entry from actions. Re-evaluate the decision area each time the screen changes. "
            "Use get_state(full=true) when you need the detailed map or deck. If the game is busy, "
            "check again after a short wait. If an action fails, read state before deciding again. "
            "Stop at the game-over screen or if the game needs manual input, and summarize the outcome."
        )

    return server


CHARACTER_ALIASES = {
    "ironclad": "IRONCLAD",
    "ic": "IRONCLAD",
    "铁甲": "IRONCLAD",
    "铁甲战士": "IRONCLAD",
    "silent": "THE_SILENT",
    "the_silent": "THE_SILENT",
    "猎手": "THE_SILENT",
    "静默猎手": "THE_SILENT",
    "defect": "DEFECT",
    "机器人": "DEFECT",
    "故障机器人": "DEFECT",
    "watcher": "WATCHER",
    "观者": "WATCHER",
}


def normalize_character(name):
    key = name.strip().casefold().replace("-", "_").replace(" ", "_")
    if key not in CHARACTER_ALIASES:
        supported = ", ".join(("ironclad", "silent", "defect", "watcher"))
        raise SystemExit(f"Unsupported character '{name}'. Choose one of: {supported}.")
    return CHARACTER_ALIASES[key]


def extract_character_option(options):
    """Extract optional --character/-c from `agent.py play` args while preserving passthrough flags."""
    character = None
    remaining = []
    i = 0
    while i < len(options):
        token = options[i]
        if token in {"--character", "-c"}:
            if i + 1 >= len(options):
                raise SystemExit("--character requires a value (ironclad, silent, defect, watcher).")
            character = normalize_character(options[i + 1])
            i += 2
            continue
        if token.startswith("--character="):
            character = normalize_character(token.split("=", 1)[1])
            i += 1
            continue
        remaining.append(token)
        i += 1
    return character, remaining


def play_apotheosis(options):
    install = os.environ.get("APOTHEOSIS_HOME")
    if not install:
        install = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Apotheosis"
    root = Path(install).expanduser().resolve()
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        raise SystemExit(f"Apotheosis Python missing: {python}\nSee README.md for setup or set APOTHEOSIS_HOME.")
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    # Both processes receive Ctrl+C. Let the bridge shut down its game and write the run log.
    with subprocess.Popen([str(python), "-X", "utf8", "-m", "sts_bridge.play", *options],
                          cwd=root, env=env) as bridge:
        try:
            return bridge.wait()
        except KeyboardInterrupt:
            bridge.wait()
            return 130


def _steam_library_roots():
    roots = []
    candidates = [
        Path("C:/Program Files (x86)/Steam"),
        Path("C:/Program Files/Steam"),
        Path("D:/steam"),
        Path("D:/Steam"),
        Path("D:/SteamLibrary"),
        Path("E:/SteamLibrary"),
        Path.home() / ".local/share/Steam",
        Path.home() / "Library/Application Support/Steam",
    ]
    seen = set()
    for base in candidates:
        if not base.exists():
            continue
        key = str(base).casefold()
        if key not in seen:
            seen.add(key)
            roots.append(base)
        vdf = base / "steamapps" / "libraryfolders.vdf"
        if vdf.is_file():
            try:
                text = vdf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for match in re.findall(r'"path"\s+"([^"]+)"', text):
                lib = Path(match.replace("\\\\", "\\"))
                lib_key = str(lib).casefold()
                if lib.exists() and lib_key not in seen:
                    seen.add(lib_key)
                    roots.append(lib)
    return roots


def discover_modthespire_paths():
    """Locate Slay the Spire game_dir, bundled Java, and ModTheSpire.jar for auto-launch."""
    game_dir = Path(os.environ["STS_GAME_DIR"]) if os.environ.get("STS_GAME_DIR") else None
    java = Path(os.environ["STS_JAVA"]) if os.environ.get("STS_JAVA") else None
    modthespire = Path(os.environ["STS_MODTHESPIRE_JAR"]) if os.environ.get("STS_MODTHESPIRE_JAR") else None

    install = os.environ.get("APOTHEOSIS_HOME")
    if not install:
        install = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Apotheosis"
    game_json = Path(install).expanduser() / "game.json"
    if game_json.is_file():
        try:
            data = json.loads(game_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if game_dir is None and data.get("game_jar"):
            game_dir = Path(data["game_jar"]).parent
        if java is None and data.get("java"):
            java = Path(data["java"])
        if modthespire is None and data.get("modthespire"):
            modthespire = Path(data["modthespire"])

    if game_dir is None or modthespire is None:
        for root in _steam_library_roots():
            steamapps = root / "steamapps" if (root / "steamapps").is_dir() else root
            cand_dir = steamapps / "common" / "SlayTheSpire"
            if game_dir is None and (cand_dir / "desktop-1.0.jar").is_file():
                game_dir = cand_dir
            cand_mts = steamapps / "workshop" / "content" / "646570" / "1605060445" / "ModTheSpire.jar"
            if modthespire is None and cand_mts.is_file():
                modthespire = cand_mts

    if game_dir is not None and modthespire is None and (game_dir / "ModTheSpire.jar").is_file():
        modthespire = game_dir / "ModTheSpire.jar"

    if java is None and game_dir is not None:
        bundled = game_dir / "jre" / "bin" / ("java.exe" if os.name == "nt" else "java")
        if bundled.is_file():
            java = bundled
        else:
            found = shutil.which("java")
            if found:
                java = Path(found)

    if (
        game_dir is None or not (game_dir / "desktop-1.0.jar").is_file()
        or java is None or not java.is_file()
        or modthespire is None or not modthespire.is_file()
    ):
        return None
    return {"game_dir": game_dir, "java": java, "modthespire": modthespire}


def discover_installed_mod_ids(game_dir):
    mod_ids = set()
    mods_dir = Path(game_dir) / "mods"
    if not mods_dir.is_dir():
        return mod_ids
    for jar in mods_dir.glob("*.jar"):
        try:
            with zipfile.ZipFile(jar) as archive:
                if "ModTheSpire.json" not in archive.namelist():
                    continue
                meta = json.loads(archive.read("ModTheSpire.json").decode("utf-8", errors="ignore"))
                modid = meta.get("modid")
                if isinstance(modid, str) and modid:
                    mod_ids.add(modid)
        except (OSError, ValueError, zipfile.BadZipFile):
            continue
    return mod_ids


def build_modthespire_command(paths, combat_backend="hybrid"):
    mods = ["basemod", "CommunicationMod"]
    if combat_backend != "local":
        installed = discover_installed_mod_ids(paths["game_dir"])
        for optional_mod in ("sts1-engine-solver", "sts1-agent-engine-companion"):
            if optional_mod in installed and optional_mod not in mods:
                mods.append(optional_mod)
    cmd = [
        str(paths["java"]),
        "-jar",
        str(paths["modthespire"]),
        "--skip-launcher",
        "--skip-intro",
        "--mods",
        ",".join(mods),
    ]
    return cmd, mods


def ensure_local_bridge(client, port, combat_backend="hybrid", auto_launch=True, launch_timeout=90.0):
    """Return a ready bridge state, auto-launching ModTheSpire if the local bridge isn't open yet."""
    try:
        return client.get_state()
    except ClientError as first_error:
        if not auto_launch or "bridge unavailable" not in str(first_error).casefold():
            raise
        paths = discover_modthespire_paths()
        if paths is None:
            raise
        cmd, mods = build_modthespire_command(paths, combat_backend=combat_backend)
        print(
            f"Local bridge not detected on port {port}. Auto-launching Modded Slay the Spire ({', '.join(mods)})...",
            flush=True,
        )
        print(
            f"Waiting for game + CommunicationMod bridge to initialize (up to {int(launch_timeout)}s)...",
            flush=True,
        )
        proc = subprocess.Popen(
            cmd,
            cwd=str(paths["game_dir"]),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = monotonic() + launch_timeout
        last_state = None
        while monotonic() < deadline:
            rc = proc.poll()
            if rc is not None and rc != 0:
                raise ClientError(
                    f"ModTheSpire exited with code {rc} before the local bridge came up."
                )
            try:
                state = client.get_state()
            except ClientError:
                sleep(1.0)
                continue
            last_state = state
            if state.get("in_game") or state.get("can_start"):
                return state
            sleep(1.0)
        if last_state is not None:
            return last_state
        raise ClientError(
            f"Launched ModTheSpire, but the local bridge at {client.base} did not become ready within "
            f"{int(launch_timeout)}s. Check CommunicationMod config (runAtGameStart=true)."
        )


def start_local_run(client, character, ascension, seed=None, timeout=45.0):
    """Start a run via CommunicationMod and wait briefly if map generation takes a moment."""
    state = None
    try:
        state = client.start(character, ascension=ascension, seed=seed)
    except ClientError as error:
        if "too long" not in str(error).casefold():
            raise
    deadline = monotonic() + timeout
    while True:
        if state is not None and state.get("in_game"):
            return state
        if monotonic() >= deadline:
            raise ClientError(f"Started {character} A{ascension}, but the run did not become ready in time.")
        sleep(1.0)
        try:
            state = client.get_state()
        except ClientError:
            state = None


def play_local_character(character, options):
    """Play Silent, Defect, or Watcher (or Ironclad local) with solver-free local combat by default."""
    parser = argparse.ArgumentParser(
        prog=f"agent.py play --character {character.lower()}",
        description="Play Silent, Defect, or Watcher using local in-combat AI + 4-character out-of-combat policy (auto-launches Modded StS if needed).",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--engine-port", type=int, default=DEFAULT_ENGINE_PORT)
    parser.add_argument("--combat-backend", choices=("hybrid", "local", "engine"), default="hybrid",
                        help="Combat backend: 'hybrid' uses local AI first and escalates complex/boss/lethal fights to solver (default); 'local' is pure solver-free; 'engine' always uses solver.")
    char_stem = {"IRONCLAD": "ironclad", "THE_SILENT": "silent", "DEFECT": "defect", "WATCHER": "watcher"}.get(character, character.lower())
    default_combat_model = DEFAULT_POLICY_DIR / f"rl_combat_{char_stem}.pt"
    parser.add_argument("--combat-model", type=Path,
                        default=default_combat_model if default_combat_model.is_file() else None,
                        help="Optional trained neural CombatNet checkpoint for local combat.")
    parser.add_argument("--ascension", type=int, default=20)
    parser.add_argument("--seed", default=None)
    parser.add_argument("--policy-dir", type=Path, default=DEFAULT_POLICY_DIR)
    default_heart = DEFAULT_POLICY_DIR / "heart-expanded.json"
    parser.add_argument("--heart", type=Path, default=default_heart if default_heart.is_file() else None)
    default_rl = DEFAULT_POLICY_DIR / ("rl_ironclad_a20.pt" if character == "IRONCLAD" else f"rl_ooc_{char_stem}.pt")
    parser.add_argument("--rl-model", type=Path,
                        default=default_rl if (character == "IRONCLAD" and default_rl.is_file()) else None,
                        help="Optional out-of-combat neural policy checkpoint (auto-loads Ironclad RL; pass explicitly or train >=200 runs for other classes).")
    parser.add_argument("--expert-mode", choices=("nosl", "sl", "all", "off"), default="nosl")
    parser.add_argument("--combat-timeout", type=float, default=180)
    parser.add_argument("--max-actions", type=int, default=4000)
    parser.add_argument("--stop-on-reward", action="store_true")
    parser.add_argument("--record", type=Path, default=None)
    parser.add_argument("--no-launch", action="store_true",
                        help="Do not auto-launch Modded Slay the Spire if the local bridge is not running.")
    parser.add_argument("--launch-timeout", type=float, default=90.0,
                        help="Maximum seconds to wait for ModTheSpire + CommunicationMod bridge after auto-launch.")
    args = parser.parse_args(options)

    allow_local_combat = args.combat_backend in {"local", "hybrid"}
    client = Client(args.port, allow_combat=allow_local_combat)
    engine = None if args.combat_backend == "local" else EngineCombat(args.engine_port, args.combat_timeout)
    rl_policy = None
    if args.rl_model is not None and args.rl_model.is_file():
        from rl.policy import load_rl_policy
        rl_policy = load_rl_policy(args.rl_model)
    combat_net = None
    if allow_local_combat and args.combat_model is not None and args.combat_model.is_file():
        from rl.combat_net import load_combat_policy
        combat_net = load_combat_policy(args.combat_model)
    try:
        state = ensure_local_bridge(
            client,
            args.port,
            combat_backend=args.combat_backend,
            auto_launch=not args.no_launch,
            launch_timeout=args.launch_timeout,
        )
        if not state.get("in_game"):
            if state.get("can_start"):
                print(f"Starting {character} A{args.ascension}" + (f" (seed {args.seed})" if args.seed else "") + "...", flush=True)
                start_local_run(client, character, ascension=args.ascension, seed=args.seed)
            else:
                raise SystemExit("Game is not in a run and main menu is not ready to start. Open Slay the Spire to the main menu first.")
        elif state.get("class") and state["class"] != character:
            raise SystemExit(
                f"Active run is {state['class']}, not {character}. "
                f"Finish/abandon the current run or run with --character {state['class'].lower()}."
            )
        result = autoplay(
            client,
            load_policies(args.policy_dir, args.heart),
            args.max_actions,
            args.stop_on_reward,
            load_expert(args.policy_dir, args.expert_mode),
            engine,
            trace=args.record,
            rl_policy=rl_policy,
            combat_backend=args.combat_backend,
            combat_net=combat_net,
        )
    except KeyboardInterrupt:
        print("Autoplay stopped.", file=sys.stderr)
        return 130
    except (ClientError, EngineError, OSError, ValueError) as error:
        tip = (
            f"Tip: {character} uses the local ModTheSpire bridge (port {args.port}) with hybrid/local combat AI "
            f"(optional solver companion on port {args.engine_port})."
            if allow_local_combat else
            f"Tip: {character} uses the local ModTheSpire bridge (port {args.port}) and "
            f"STS1 Engine Solver + Companion (port {args.engine_port}). Launch Modded Slay the Spire first."
        )
        print(f"{error}\n{tip}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def play_command(options):
    character, remaining = extract_character_option(options)
    local_only_flags = ("--combat-backend", "--combat-model", "--rl-model", "--no-launch")
    force_local = any(
        tok == flag or tok.startswith(flag + "=")
        for tok in remaining
        for flag in local_only_flags
    )
    if (character is None or character == "IRONCLAD") and not force_local:
        return play_apotheosis(remaining)
    return play_local_character(character or "IRONCLAD", remaining)


def main():
    if len(sys.argv) == 1 or sys.argv[1] == "play":
        sys.exit(play_command(sys.argv[2:]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--record", type=Path, help="Record successful explicit act calls as demonstrations.")
    commands = parser.add_subparsers(dest="command", required=True)
    play = commands.add_parser("play", help="Start a run (Ironclad via Apotheosis; Silent/Defect/Watcher via local engine + policy).")
    commands.add_parser("health", help="Check that the local game bridge is running.")
    state = commands.add_parser("state", help="Read and print game state.")
    state.add_argument("--full", action="store_true")
    action = commands.add_parser("act", help="Apply one action from the current snapshot.")
    action.add_argument("state_id")
    action.add_argument("action")
    action.add_argument("--index", type=int)
    action.add_argument("--target", type=int)
    commands.add_parser("mcp", help="Run the MCP server over stdin/stdout.")
    auto = commands.add_parser("autoplay", help="Experimental local policies and combat solver for the current run.")
    auto.add_argument("--policy-dir", type=Path, default=DEFAULT_POLICY_DIR)
    auto.add_argument("--heart", type=Path, help="Override only the A20 card and campfire model for a comparison run.")
    auto.add_argument("--rl-model", type=Path, help="Optional Route A PyTorch checkpoint for out-of-combat decisions.")
    auto.add_argument("--expert-mode", choices=("nosl", "sl", "all", "off"), default="nosl",
                      help="Choose which sourced expert game modes to apply (default: nosl).")
    auto.add_argument("--combat-backend", choices=("hybrid", "local", "engine"), default="hybrid",
                      help="Combat uses local AI first and escalates complex/boss/lethal fights to solver by default ('hybrid'); also supports 'local' and 'engine'.")
    auto.add_argument("--combat-model", type=Path, default=None,
                      help="Optional neural CombatNet checkpoint used when --combat-backend local.")
    auto.add_argument("--engine-port", type=int, default=DEFAULT_ENGINE_PORT)
    auto.add_argument("--combat-timeout", type=float, default=180, help="Maximum seconds for one engine-controlled fight.")
    auto.add_argument("--max-actions", type=int, default=1000, help="Maximum commands from this client; a delegated fight counts as one.")
    auto.add_argument("--stop-on-reward", action="store_true")
    args = parser.parse_args()

    if args.command == "play":
        play.error("Use agent.py play [game options]. The local bridge flags belong to the other commands.")

    if args.record and args.command not in {"act", "mcp", "autoplay"}:
        parser.error("--record supports act, mcp and autoplay.")
    if args.command == "autoplay" and args.max_actions < 1:
        parser.error("--max-actions must be positive.")
    if args.command == "autoplay" and (not 1 <= args.engine_port <= 65535 or not 0 < args.combat_timeout < float("inf")):
        parser.error("Choose a valid engine port and a positive, finite combat timeout.")

    allow_local_combat = (args.command == "autoplay" and args.combat_backend in {"local", "hybrid"})
    client = Client(args.port, None if args.command == "autoplay" else args.record, allow_combat=allow_local_combat)
    try:
        if args.command == "mcp":
            make_mcp(client).run()
            return
        if args.command == "autoplay":
            engine = None if args.combat_backend == "local" else EngineCombat(args.engine_port, args.combat_timeout)
            rl_policy = None
            if args.rl_model is not None:
                from rl.policy import load_rl_policy
                rl_policy = load_rl_policy(args.rl_model)
            combat_net = None
            if allow_local_combat:
                cm_path = args.combat_model or (DEFAULT_POLICY_DIR / "rl_combat_ironclad.pt")
                if cm_path.is_file():
                    from rl.combat_net import load_combat_policy
                    combat_net = load_combat_policy(cm_path)
            result = autoplay(client, load_policies(args.policy_dir, args.heart), args.max_actions, args.stop_on_reward,
                              load_expert(args.policy_dir, args.expert_mode), engine, trace=args.record,
                              rl_policy=rl_policy, combat_backend=args.combat_backend, combat_net=combat_net)
        elif args.command == "health":
            result = client.request("/health")
        elif args.command == "state":
            result = client.get_state(args.full)
        else:
            result = client.act(args.state_id, args.action, args.index, args.target)
    except KeyboardInterrupt:
        parser.exit(130, "Autoplay stopped.\n" if args.command == "autoplay" else "Stopped.\n")
    except (ClientError, EngineError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
