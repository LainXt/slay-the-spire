"""Run as the external process started by CommunicationMod."""

import argparse
import json
import re
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Lock, Thread
from uuid import uuid4

from decision import decision_context, is_combat

HOST = "127.0.0.1"
DEFAULT_PORT = 8766
CLIENT_HEADER = "X-STS1-Agent"
REPLY_TIMEOUT = 20
VALID_CHARACTERS = {"IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER"}
SEED_RE = re.compile(r"[0-9A-Z]{1,13}")
# Selections the game can leave open in combat (Gambling Chip, Discovery, potions, a
# solver route that ended mid-choice). The client may answer them while the solver is idle;
# the companion still rejects writes whenever the solver owns the fight.
COMBAT_SELECTIONS = {"HAND_SELECT", "GRID", "CARD_REWARD"}


def combat_selection(state):
    return is_combat(state) and state.get("screen_type") in COMBAT_SELECTIONS


class BridgeError(Exception):
    def __init__(self, message, status=HTTPStatus.CONFLICT):
        super().__init__(message)
        self.status = status


def ready_for_action(message):
    if not message["ready_for_command"]:
        return False
    if message["in_game"]:
        state = message["game_state"]
        # CommunicationMod can report readiness before the next hand is dealt.
        if state["room_phase"] == "COMBAT" and state["screen_type"] == "NONE":
            return "end" in message["available_commands"]
    return True


def game_actions(message, allow_combat=False):
    if not ready_for_action(message) or not message["in_game"]:
        return []

    state = message["game_state"]
    selection = combat_selection(state)
    in_combat_normal = is_combat(state) and not selection
    if in_combat_normal and not allow_combat:
        return []
    combat = state.get("combat_state", {})
    commands = set(message["available_commands"])
    targets = [index for index, monster in enumerate(combat.get("monsters", []))
               if not monster["is_gone"] and not monster["half_dead"]]
    actions = []

    if in_combat_normal and allow_combat:
        if "play" in commands:
            for index, card in enumerate(combat.get("hand", [])):
                if card.get("is_playable") and (not card.get("has_target") or targets):
                    action = {"action": "play_card", "index": index, "label": card["name"]}
                    if card.get("has_target"):
                        action["target_indices"] = targets
                    actions.append(action)

    if "potion" in commands and not selection:
        for index, potion in enumerate(state.get("potions", [])):
            if potion["can_use"] and (not potion["requires_target"] or targets):
                action = {"action": "use_potion", "index": index, "label": potion["name"]}
                if potion["requires_target"]:
                    action["target_indices"] = targets
                actions.append(action)

    if in_combat_normal and allow_combat:
        if "end" in commands:
            actions.append({"action": "end_turn"})
        return actions

    if "choose" in commands:
        actions.extend({"action": "choose", "index": index, "label": label}
                       for index, label in enumerate(state.get("choice_list", [])))
    for action in ("proceed", "confirm", "return", "skip", "cancel", "leave"):
        if action in commands:
            actions.append({"action": action})
    if (state.get("screen_type") == "CARD_REWARD" and state.get("screen_state", {}).get("skip_available")
            and not commands.intersection({"skip", "return", "cancel", "leave"})):
        actions.append({"action": "skip"})
    return actions


def command_for(message, action, index, target, allow_combat=False):
    if (message["in_game"] and is_combat(message["game_state"])
            and not combat_selection(message["game_state"]) and not allow_combat):
        raise BridgeError("Combat belongs to the in-game engine solver. Use solve_combat or autoplay.")
    if (index is not None and type(index) is not int) or (target is not None and type(target) is not int):
        raise BridgeError("Indices must be integers.", HTTPStatus.BAD_REQUEST)

    for choice in game_actions(message, allow_combat=allow_combat):
        if choice["action"] == action and choice.get("index") == index:
            break
    else:
        raise BridgeError("The action is unavailable in this state. Read the latest state.")

    legal_targets = choice.get("target_indices", [None])
    if target not in legal_targets:
        raise BridgeError(f"Invalid target. Expected one of {legal_targets}.")

    if action == "play_card":
        # CommunicationMod's `play` command uses 1-based hand indices and 0-based target indices.
        command = f"play {index + 1}"
    elif action == "end_turn":
        command = "end"
    elif action == "use_potion":
        command = f"potion use {index}"
    elif action == "choose":
        command = f"choose {index}"
    else:
        command = action
    return command if target is None else f"{command} {target}"


def state_view(state_id, message, full=False, allow_combat=False):
    result = {
        "state_id": state_id,
        "in_game": message["in_game"],
        "ready_for_command": ready_for_action(message),
        "actions": game_actions(message, allow_combat=allow_combat),
    }
    if full:
        result["raw"] = message
    if not message["in_game"]:
        result["can_start"] = ready_for_action(message) and "start" in message.get("available_commands", [])
        return result

    state = message["game_state"]
    for key in ("seed", "class", "act", "floor", "act_boss", "ascension_level", "gold", "current_hp",
                "max_hp", "room_type", "room_phase", "screen_type", "screen_state", "relics", "potions", "keys"):
        if key in state:
            result[key] = state[key]
    if "combat_state" in state:
        combat = state["combat_state"]
        if "deck" in state:
            result["deck_card_ids"] = [card["id"] for card in state["deck"]]
        result["combat"] = {key: combat[key] for key in ("turn", "player", "hand", "monsters")}
        result["combat"]["pile_sizes"] = {
            key: len(combat[key]) for key in ("draw_pile", "discard_pile", "exhaust_pile")
        }
    decision = decision_context(state, result["actions"])
    if decision is not None:
        result["decision"] = decision
    return result


class GameBridge:
    def __init__(self):
        self.session = uuid4().hex
        self.revision = 0
        self.received = 0
        self.message = None
        self.error = None
        self.condition = Condition()
        self.request_lock = Lock()

    @property
    def state_id(self):
        return f"{self.session}-{self.revision}"

    def receive(self, message):
        with self.condition:
            self.received += 1
            self.error = message.get("error")
            if self.error is not None:
                self.message = None
            elif message != self.message:
                self.revision += 1
                self.message = message
            self.condition.notify_all()

    def request(self, command, *, stable=False):
        # Caller holds the condition and serializes requests to the game.
        received_before = self.received
        if stable:
            self.message = None
        try:
            print(command, flush=True)
        except OSError as error:
            raise BridgeError("The game pipe closed.", HTTPStatus.SERVICE_UNAVAILABLE) from error

        def received_reply():
            return self.received > received_before and (
                self.error is not None or not stable or ready_for_action(self.message)
            )

        if not self.condition.wait_for(received_reply, REPLY_TIMEOUT):
            message = "The game took too long to respond. Read the state before attempting any action."
            raise BridgeError(message, HTTPStatus.GATEWAY_TIMEOUT)
        if self.error is not None:
            raise BridgeError(f"CommunicationMod reported: {self.error}")

    def get_state(self, full=False, allow_combat=False):
        with self.request_lock, self.condition:
            self.request("state")
            return state_view(self.state_id, self.message, full, allow_combat=allow_combat)

    def act(self, state_id, action, index, target, allow_combat=False):
        with self.request_lock, self.condition:
            if state_id != self.state_id or self.message is None:
                raise BridgeError("This state has expired. Read the latest state.")
            self.request("state")
            if state_id != self.state_id:
                raise BridgeError("The game state changed. Read the latest state.")
            command = command_for(self.message, action, index, target, allow_combat=allow_combat)
            self.request(command, stable=True)
            return state_view(self.state_id, self.message, allow_combat=allow_combat)

    def start(self, character, ascension, seed=None):
        if character not in VALID_CHARACTERS:
            raise BridgeError(f"Invalid character: {character}.", HTTPStatus.BAD_REQUEST)
        if type(ascension) is not int or not 0 <= ascension <= 20:
            raise BridgeError("Ascension must be an integer between 0 and 20.", HTTPStatus.BAD_REQUEST)
        if seed is not None and (not isinstance(seed, str) or not SEED_RE.fullmatch(seed)):
            raise BridgeError("Seed must be 1 to 13 uppercase alphanumeric characters.", HTTPStatus.BAD_REQUEST)
        with self.request_lock, self.condition:
            self.request("state")
            if (self.message is None or self.message.get("in_game")
                    or "start" not in self.message.get("available_commands", [])):
                raise BridgeError("A new run can only be started from the main menu.")
            command = f"start {character} {ascension}" + (f" {seed}" if seed else "")
            self.request(command, stable=True)
            return state_view(self.state_id, self.message)


class BridgeHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.handle_request()

    def do_POST(self):
        self.handle_request()

    def handle_request(self):
        try:
            expected_host = f"{HOST}:{self.server.server_port}"
            if self.headers.get("Host") != expected_host or self.headers.get("Origin"):
                raise BridgeError("This API only accepts local clients.", HTTPStatus.FORBIDDEN)
            if self.command == "GET" and self.path == "/health":
                result = {"bridge": "sts1-agent", "port": self.server.server_port}
            elif self.command == "GET" and (self.path == "/state" or self.path.startswith("/state?")):
                query = self.path.partition("?")[2].split("&")
                result = self.server.bridge.get_state(full="full=1" in query, allow_combat="combat=1" in query)
            elif self.command == "POST" and self.path == "/action":
                result = self.handle_action()
            elif self.command == "POST" and self.path == "/start":
                result = self.handle_start()
            else:
                raise BridgeError("Endpoint not found.", HTTPStatus.NOT_FOUND)
        except BridgeError as error:
            self.reply(error.status, {"error": str(error)})
        else:
            self.reply(HTTPStatus.OK, result)

    def handle_action(self):
        if self.headers.get(CLIENT_HEADER) != "1":
            raise BridgeError(f"{CLIENT_HEADER}: 1 is required.", HTTPStatus.FORBIDDEN)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            state_id = body["state_id"]
            action = body["action"]
            if not isinstance(state_id, str) or not isinstance(action, str):
                raise ValueError
        except (KeyError, TypeError, ValueError) as error:
            raise BridgeError("Expected a JSON action with state_id and action.", HTTPStatus.BAD_REQUEST) from error
        return self.server.bridge.act(
            state_id, action, body.get("index"), body.get("target"),
            allow_combat=bool(body.get("allow_combat", False)),
        )

    def handle_start(self):
        if self.headers.get(CLIENT_HEADER) != "1":
            raise BridgeError(f"{CLIENT_HEADER}: 1 is required.", HTTPStatus.FORBIDDEN)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            character = body["character"]
            ascension = body["ascension"]
            seed = body.get("seed")
            if (not isinstance(character, str) or type(ascension) is not int
                    or (seed is not None and not isinstance(seed, str))):
                raise ValueError
        except (KeyError, TypeError, ValueError) as error:
            raise BridgeError("Expected JSON with character, ascension, and optional seed.", HTTPStatus.BAD_REQUEST) from error
        return self.server.bridge.start(character, ascension, seed)

    def reply(self, status, payload):
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--training-character", choices=("IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER"),
                        help="Start one fresh A20 run when the game offers start. Use with an isolated profile.")
    parser.add_argument("--training-seed", help="Optional in-game seed code for the isolated A20 run.")
    # The original Java mod uses its JVM default encoding. Its CJK fork sends UTF-8.
    parser.add_argument("--encoding", default="utf-8")
    args = parser.parse_args()
    if args.training_seed and (not args.training_character or not re.fullmatch(r"[0-9A-Z]{1,13}", args.training_seed)):
        parser.error("--training-seed requires a training character and an uppercase in-game seed code.")

    bridge = GameBridge()
    with ThreadingHTTPServer((HOST, args.port), BridgeHandler) as server:
        server.bridge = bridge
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            print(f"STS1 Agent listening on {HOST}:{server.server_port}", file=sys.stderr, flush=True)
            print("ready", flush=True)
            for line in sys.stdin.buffer:
                try:
                    message = json.loads(line.decode(args.encoding, errors="replace"))
                    if not isinstance(message, dict) or "ready_for_command" not in message:
                        raise ValueError("Expected a CommunicationMod message")
                except ValueError as error:
                    print(f"Ignored malformed game message: {error}", file=sys.stderr, flush=True)
                    continue
                bridge.receive(message)
                if (args.training_character and not message.get("in_game") and message["ready_for_command"]
                        and "start" in message.get("available_commands", [])):
                    seed = f" {args.training_seed}" if args.training_seed else ""
                    print(f"start {args.training_character} 20{seed}", flush=True)
                    args.training_character = None
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    main()
