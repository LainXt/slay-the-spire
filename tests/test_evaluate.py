import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from agent import autoplay
from engine_combat import EngineError
from evaluate import evaluate, parse_seed_file, summarize_trace
from game_bridge import BridgeError, GameBridge, state_view


class EvaluateTest(TestCase):
    def test_bridge_start_validates_and_sends_start_command(self):
        menu = {
            "in_game": False,
            "ready_for_command": True,
            "available_commands": ["start", "state"],
        }
        in_game = {
            "in_game": True,
            "ready_for_command": True,
            "available_commands": ["choose", "state"],
            "game_state": {"room_phase": "EVENT", "screen_type": "EVENT"},
        }
        self.assertTrue(state_view("x", menu)["can_start"])

        bridge = GameBridge()
        sent = []

        def fake_request(command, *, stable=False):
            sent.append((command, stable))
            bridge.message = menu if command == "state" else in_game

        with patch.object(bridge, "request", side_effect=fake_request):
            result = bridge.start("IRONCLAD", 20, "ABC")
        self.assertEqual(sent, [("state", False), ("start IRONCLAD 20 ABC", True)])
        self.assertTrue(result["in_game"])

        with patch.object(bridge, "request", side_effect=lambda cmd, **kw: setattr(bridge, "message", in_game)):
            with self.assertRaisesRegex(BridgeError, "main menu"):
                bridge.start("IRONCLAD", 20, "ABC")

        for args in (("NOT_A_CLASS", 20, None), ("IRONCLAD", 21, None), ("IRONCLAD", True, None), ("IRONCLAD", 20, "abc")):
            with self.subTest(args=args), self.assertRaises(BridgeError):
                bridge.start(*args)

    def test_autoplay_unattended_exits_with_stalled_on_combat_error(self):
        combat = {
            "in_game": True,
            "state_id": "c1",
            "seed": 1,
            "class": "IRONCLAD",
            "ready_for_command": True,
            "room_phase": "COMBAT",
            "screen_type": "NONE",
            "floor": 5,
            "combat": {"turn": 1, "player": {"current_hp": 70, "block": 0, "energy": 3}, "hand": [], "monsters": []},
        }
        client, engine = Mock(), Mock()
        client.get_state.return_value = combat
        engine.run_fight.side_effect = EngineError("x")
        with patch("agent.sleep"):
            result = autoplay(client, {}, 10, False, combat_engine=engine, unattended=True)
        self.assertIn("stalled", result)
        self.assertTrue(result["stalled"].startswith("combat:"))

    def test_summarize_trace_computes_hp_loss_and_acts_cleared(self):
        with TemporaryDirectory() as tmp:
            trace = Path(tmp) / "run.jsonl"
            rows = [
                {"kind": "fight", "state": {"floor": 3, "current_hp": 70}, "hp_after": 60},
                {"kind": "fight", "state": {"floor": 20, "current_hp": 50}, "hp_after": 45},
                {"kind": "stop", "state": {"floor": 20}, "result": {"floor": 20, "victory": False}},
            ]
            trace.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            summary = summarize_trace(trace)
        self.assertEqual(summary["hp_lost_by_act"], {"1": 10, "2": 5, "3": 0, "4": 0})
        self.assertEqual(summary["floor"], 20)
        self.assertEqual(summary["acts_cleared"], 1)
        self.assertEqual(summary["fights"], 2)

    def test_evaluate_runs_batch_and_stops_on_stall(self):
        class FakeClient:
            def __init__(self):
                self.in_game = False
                self.started = []

            def get_state(self):
                if not self.in_game:
                    return {"in_game": False, "ready_for_command": True, "can_start": True, "actions": []}
                return {"in_game": True, "ready_for_command": True, "screen_type": "EVENT", "actions": []}

            def start(self, character, ascension, seed=None):
                self.started.append((character, ascension, seed))
                self.in_game = True
                return self.get_state()

        with TemporaryDirectory() as tmp, patch("evaluate.sleep"):
            client = FakeClient()

            def run_ok(trace):
                trace.write_text(
                    json.dumps({"kind": "stop", "state": {"floor": 10}, "result": {"floor": 10, "screen_type": "GAME_OVER"}}) + "\n",
                    encoding="utf-8",
                )
                client.in_game = False
                return {"floor": 10, "screen_type": "GAME_OVER"}

            out = Path(tmp) / "batch1"
            summaries, agg = evaluate(client, ["SEED1", "SEED2"], "IRONCLAD", 20, out, run_ok)
            self.assertEqual(len(summaries), 2)
            self.assertEqual(len((out / "summary.jsonl").read_text(encoding="utf-8").splitlines()), 2)
            self.assertTrue((out / "aggregate.json").exists())
            self.assertEqual(agg["runs"], 2)
            self.assertEqual(agg["mean_floor"], 10.0)

            client2 = FakeClient()

            def run_stall(trace):
                return {"floor": 4, "screen_type": "EVENT", "stalled": "decision: EVENT"}

            out2 = Path(tmp) / "batch2"
            summaries2, agg2 = evaluate(client2, ["SEED1", "SEED2"], "IRONCLAD", 20, out2, run_stall)
            self.assertEqual(len(summaries2), 1)
            self.assertEqual(len((out2 / "summary.jsonl").read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(agg2["stalls"], 1)

    def test_parse_seed_file_ignores_comments_and_blanks(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "seeds.txt"
            path.write_text("# header\n\n4HIXW67JZKXZ2 # known\nSPIRE01\n", encoding="utf-8")
            self.assertEqual(parse_seed_file(path), ["4HIXW67JZKXZ2", "SPIRE01"])
