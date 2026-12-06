"""Hand combat to the local, in-game engine solver companion."""

import json
from time import monotonic, sleep
import sys
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4


DEFAULT_ENGINE_PORT = 8767


class EngineError(Exception):
    pass


class CombatStopped(EngineError):
    """The solver disarmed. The bridge can still observe a pending room transition."""


class CombatTimeout(CombatStopped):
    """One handoff used its whole time budget. The caller may hand the fight over again."""


class EngineCombat:
    def __init__(self, port=DEFAULT_ENGINE_PORT, deadline=180):
        self.url = f"http://127.0.0.1:{port}"
        self.opener = build_opener(ProxyHandler({}))
        self.deadline = deadline

    def request(self, endpoint, session, floor=None):
        headers = {"X-STS1-Session": session}
        if floor is not None:
            headers["X-STS1-Floor"] = str(floor)
        request = Request(self.url + endpoint, data=b"", headers=headers, method="POST")
        try:
            try:
                response = self.opener.open(request, timeout=3)
            except HTTPError as error:
                response = error
            with response:
                result = json.load(response)
        except (OSError, URLError, ValueError) as error:
            raise EngineError("Cannot reach STS1 Agent Combat Companion. Enable it and the engine solver in ModTheSpire.") from error
        if not isinstance(result, dict) or "status" not in result:
            raise EngineError("Unexpected response from the engine solver companion.")
        return result

    def run_fight(self, floor):
        session = uuid4().hex
        started_at = monotonic()
        try:
            result = self.request("/start", session, floor=floor)
            if result.get("potions_offered") is False:
                print("Engine solver has potion use disabled. Enable it in the solver panel to include potions in search.",
                      file=sys.stderr, flush=True)
            while result["status"] in {"queued", "running"}:
                if monotonic() - started_at >= self.deadline:
                    raise CombatTimeout("The engine solver reached the fight time limit.")
                sleep(.35)
                result = self.request("/status", session)
            if result["status"] != "complete":
                if result["status"] == "stalled" and result.get("message") == "The in-game solver stopped before the battle finished.":
                    raise CombatStopped(result["message"])
                raise EngineError(result.get("message") or f'Engine solver stopped ({result["status"]}).')
        finally:
            try:
                stopped = self.request("/stop", session)
                if stopped["status"] in {"queued", "running"}:
                    print("Engine stop queued. Any move already sent to the game may still resolve.", file=sys.stderr)
            except EngineError:
                # The companion's lease also revokes execution when polling stops.
                pass
