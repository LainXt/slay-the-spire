from unittest import TestCase
from unittest.mock import Mock, patch

from agent import ClientError, autoplay, wait_for_combat_exit, wait_for_run_decision
from engine_combat import EngineCombat, EngineError


class EngineCombatTest(TestCase):
    def test_combat_pause_survives_restart_and_resumes_at_card_picker(self):
        combat = {"in_game": True, "ready_for_command": True, "room_phase": "COMBAT", "screen_type": "NONE",
                  "class": "IRONCLAD", "floor": 6, "seed": 123}
        picker = {**combat, "room_phase": "COMPLETE", "screen_type": "CARD_REWARD", "state_id": "pick",
                  "decision": {"area": "deckbuilding"}, "actions": [{"action": "skip"}]}
        client, engine = Mock(), Mock()
        engine.run_fight.side_effect = EngineError("Solver stopped.")
        client.get_state.side_effect = [combat, combat, ClientError("Bridge unavailable"), {"in_game": False}, picker]
        client.act.return_value = {**picker, "screen_type": "GAME_OVER"}
        with patch("agent.sleep"), patch("agent.choose_action", return_value=({"action": "skip", "token": "skip"}, "rules")):
            result = autoplay(client, {}, 5, False, combat_engine=engine)
        self.assertEqual(result["screen_type"], "GAME_OVER")
        engine.run_fight.assert_called_once_with(6)
        client.act.assert_called_once_with("pick", action="skip")
        client.get_state.side_effect = [{**picker, "seed": 124}]
        with self.assertRaisesRegex(ClientError, "different run"):
            wait_for_run_decision(client, combat)

    def test_default_uses_solver_and_propagates_failure_without_sending_a_move(self):
        client = Mock()
        client.get_state.return_value = {"in_game": True, "floor": 8, "room_phase": "COMBAT",
                                         "screen_type": "NONE", "ready_for_command": True}
        with patch("agent.EngineCombat") as engine:
            engine.return_value.run_fight.side_effect = EngineError("No verified line")
            with self.assertRaisesRegex(EngineError, "No verified line"):
                autoplay(client, {}, 1, False)
            engine.return_value.run_fight.assert_called_once_with(8)
        client.act.assert_not_called()

    def test_open_toolbox_picker_is_handed_to_engine(self):
        client, engine = Mock(), Mock()
        picker = {"in_game": True, "floor": 8, "room_phase": "COMBAT",
                                         "screen_type": "CARD_REWARD", "ready_for_command": True,
                                         "combat": {"turn": 1}, "relics": [{"id": "Toolbox"}]}
        client.get_state.side_effect = [picker, {**picker, "screen_type": "COMBAT_REWARD", "room_phase": "COMPLETE"}]
        autoplay(client, {}, 1, False, combat_engine=engine)
        engine.run_fight.assert_called_once_with(8)
        client.act.assert_not_called()
        engine.reset_mock()
        client.get_state.side_effect = [{**picker, "relics": []}]
        with self.assertRaisesRegex(ClientError, "CARD_REWARD"):
            autoplay(client, {}, 1, False, combat_engine=engine)
        engine.run_fight.assert_not_called()
        client.act.assert_not_called()

    def test_engine_only_owns_combat_and_cli_resumes_in_reward(self):
        combat = {"in_game": True, "floor": 3, "screen_type": "NONE", "ready_for_command": True,
                  "decision": {"area": "combat"}}
        reward = {**combat, "screen_type": "COMBAT_REWARD", "decision": {"area": "event"}}

        class Client:
            def __init__(self):
                self.states = iter((combat, combat, reward))

            def get_state(self):
                return next(self.states)

            def act(self, *args, **kwargs):
                raise AssertionError("Python must not issue game actions while the engine owns combat.")

        engine = EngineCombat()
        with patch.object(engine, "run_fight") as run, patch("agent.sleep"):
            final = autoplay(Client(), {}, 10, True, combat_engine=engine)
        run.assert_called_once_with(3)
        self.assertEqual(final, {"steps": 1, "floor": 3, "screen_type": "COMBAT_REWARD"})

    def test_polling_keeps_one_token_and_stall_always_stops(self):
        engine = EngineCombat()
        with patch("engine_combat.sleep"), patch.object(engine, "request", side_effect=(
            {"status": "queued"}, {"status": "running"}, {"status": "stalled", "message": "No verified line"}, {"status": "idle"},
        )) as request:
            with self.assertRaisesRegex(EngineError, "No verified line"):
                engine.run_fight(8)
        self.assertEqual([call.args[0] for call in request.call_args_list], ["/start", "/status", "/status", "/stop"])
        self.assertEqual(len({call.args[1] for call in request.call_args_list}), 1)
        self.assertEqual(request.call_args_list[0].kwargs, {"floor": 8})

    def test_disarmed_solver_only_resumes_after_observed_same_room_result(self):
        combat = {"in_game": True, "floor": 33, "screen_type": "NONE", "ready_for_command": True,
                  "decision": {"area": "combat"}}
        reward = {**combat, "screen_type": "COMBAT_REWARD", "decision": {"area": "event"}}
        client = Mock()
        client.get_state.side_effect = [combat, {**combat, "decision": {}}, reward]
        engine = EngineCombat()
        with patch.object(engine, "request", side_effect=[
                {"status": "stalled", "message": "The in-game solver stopped before the battle finished."},
                {"status": "idle"}]), patch("agent.sleep"):
            result = autoplay(client, {}, 10, True, combat_engine=engine)
        self.assertEqual(result["screen_type"], "COMBAT_REWARD")
        client.act.assert_not_called()
        client.get_state.side_effect = [combat]
        with patch("agent.monotonic", side_effect=[0, 25]), self.assertRaises(ClientError):
            wait_for_combat_exit(client, 33, require_result=True)
