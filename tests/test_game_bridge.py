from unittest import TestCase
from unittest.mock import patch

from game_bridge import BridgeError, GameBridge, command_for, state_view


class CombatReadinessTest(TestCase):
    def test_command_waits_past_early_ready_message_during_new_turn(self):
        bridge = GameBridge()
        drawing = {
            "in_game": True,
            "ready_for_command": True,
            "available_commands": ["key", "click", "wait", "state"],
            "game_state": {"room_phase": "COMBAT", "screen_type": "NONE"},
        }
        hand_dealt = {**drawing, "available_commands": ["end", *drawing["available_commands"]]}

        def deliver_replies(is_ready, timeout):
            bridge.receive(drawing)
            self.assertFalse(is_ready())
            self.assertFalse(state_view(bridge.state_id, drawing)["ready_for_command"])
            bridge.receive(hand_dealt)
            return is_ready()

        with bridge.condition, patch("builtins.print") as send:
            with patch.object(bridge.condition, "wait_for", side_effect=deliver_replies):
                bridge.request("end", stable=True)
        send.assert_called_once_with("end", flush=True)
        view = state_view(bridge.state_id, bridge.message)
        self.assertTrue(view["ready_for_command"])
        self.assertEqual(view["actions"], [])

    def test_bridge_rejects_single_moves_before_solver_acquires_combat(self):
        for action in ("play_card", "use_potion", "end_turn"):
            with self.subTest(action=action):
                message = {"in_game": True, "ready_for_command": True, "available_commands": ["end", "choose"],
                           "game_state": {"room_phase": "COMBAT", "screen_type": "NONE", "choice_list": ["a"]}}
                with self.assertRaisesRegex(BridgeError, "engine solver"):
                    command_for(message, action, None, None)
                self.assertEqual(state_view("current", message)["actions"], [])

    def test_bridge_allows_combat_selection_screens_without_potions(self):
        for screen in ("CARD_REWARD", "HAND_SELECT", "GRID"):
            with self.subTest(screen=screen):
                message = {
                    "in_game": True,
                    "ready_for_command": True,
                    "available_commands": ["choose", "confirm", "potion"],
                    "game_state": {
                        "room_phase": "COMBAT",
                        "screen_type": screen,
                        "choice_list": ["a"],
                        "potions": [{"id": "Fire Potion", "can_use": True, "requires_target": False}],
                    },
                }
                actions = state_view("current", message)["actions"]
                self.assertEqual(actions, [{"action": "choose", "index": 0, "label": "a"}, {"action": "confirm"}])
                self.assertFalse(any(a["action"] == "use_potion" for a in actions))
                self.assertEqual(command_for(message, "choose", 0, None), "choose 0")
                self.assertEqual(command_for(message, "confirm", None, None), "confirm")

    def test_bridge_allow_combat_exposes_and_formats_local_combat_moves(self):
        message = {
            "in_game": True,
            "ready_for_command": True,
            "available_commands": ["play", "end", "potion"],
            "game_state": {
                "room_phase": "COMBAT",
                "screen_type": "NONE",
                "potions": [{"id": "Fire Potion", "name": "Fire Potion", "can_use": True, "requires_target": True}],
                "combat_state": {
                    "turn": 1,
                    "player": {"current_hp": 70, "max_hp": 80, "block": 0, "energy": 3},
                    "hand": [
                        {"id": "Strike_R", "name": "Strike", "is_playable": True, "has_target": True},
                        {"id": "Defend_R", "name": "Defend", "is_playable": True, "has_target": False},
                    ],
                    "monsters": [
                        {"id": "Cultist", "current_hp": 40, "is_gone": False, "half_dead": False},
                    ],
                    "draw_pile": [],
                    "discard_pile": [],
                    "exhaust_pile": [],
                },
            },
        }
        # Default stays locked for backward compatibility
        self.assertEqual(state_view("current", message)["actions"], [])
        with self.assertRaisesRegex(BridgeError, "engine solver"):
            command_for(message, "play_card", 0, 0)

        # Opt-in allow_combat=True exposes play_card, use_potion, end_turn
        view = state_view("current", message, allow_combat=True)
        action_types = [a["action"] for a in view["actions"]]
        self.assertIn("play_card", action_types)
        self.assertIn("use_potion", action_types)
        self.assertIn("end_turn", action_types)
        # CommunicationMod play is 1-based hand index, 0-based monster target
        self.assertEqual(command_for(message, "play_card", 0, 0, allow_combat=True), "play 1 0")
        self.assertEqual(command_for(message, "play_card", 1, None, allow_combat=True), "play 2")
        self.assertEqual(command_for(message, "use_potion", 0, 0, allow_combat=True), "potion use 0 0")
        self.assertEqual(command_for(message, "end_turn", None, None, allow_combat=True), "end")
