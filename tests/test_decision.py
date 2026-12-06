from unittest import TestCase

from decision import decision_context


class DecisionContextTest(TestCase):
    def test_map_matches_legal_choice_indices_and_follows_connected_rooms(self):
        left = {"x": 1, "y": 0, "symbol": "M"}
        right = {"x": 4, "y": 0, "symbol": "M"}
        campfire = {"x": 0, "y": 1, "symbol": "R"}
        elite = {"x": 3, "y": 1, "symbol": "E"}
        state = {
            "screen_type": "MAP", "room_phase": "COMPLETE",
            "screen_state": {"next_nodes": [left, right]},
            "map": [{**left, "children": [campfire]}, {**right, "children": [elite]}, campfire, elite],
        }
        actions = [
            {"action": "choose", "index": 0, "label": "x=4"},
            {"action": "choose", "index": 1, "label": "x=1"},
            {"action": "return"},
        ]

        result = decision_context(state, actions)

        self.assertEqual(result["area"], "route")
        self.assertEqual(result["context"]["branches"], [
            {"index": 0, "node": right, "nearest_rooms": {"fight": 1, "elite": 2}, "paths": ("ME",)},
            {"index": 1, "node": left, "nearest_rooms": {"fight": 1, "campfire": 2}, "paths": ("MR",)},
        ])

    def test_card_rewards_use_deckbuilding_only_for_permanent_changes(self):
        card = {"id": "Strike_R", "name": "打击", "type": "ATTACK", "upgrades": 0}
        reward = {"screen_type": "CARD_REWARD", "room_phase": "COMPLETE", "deck": [card, card]}
        result = decision_context(reward, [])
        self.assertEqual(result["area"], "deckbuilding")
        self.assertEqual(result["context"]["deck"]["cards"], [{**card, "copies": 2}])

        for screen in ("CARD_REWARD", "HAND_SELECT", "GRID"):
            with self.subTest(screen=screen):
                state = {**reward, "screen_type": screen, "room_phase": "COMBAT"}
                self.assertEqual(decision_context(state, [])["area"], "combat")

    def test_visible_attacks_count_hits_and_identify_unknown_intents(self):
        monster = {"is_gone": False, "half_dead": False}
        state = {
            "screen_type": "NONE", "room_phase": "COMBAT",
            "combat_state": {"monsters": [
                {**monster, "intent": "ATTACK_DEBUFF", "move_adjusted_damage": 5, "move_hits": 3},
                {**monster, "intent": "NONE"},
                {**monster, "is_gone": True, "intent": "ATTACK", "move_adjusted_damage": 99, "move_hits": 1},
                {**monster, "intent": "ATTACK"},
                {**monster, "intent": "BUFF"},
            ]},
        }

        result = decision_context(state, [])

        self.assertEqual(result["area"], "combat")
        self.assertEqual(result["context"], {
            "visible_attack_damage_before_block": 15, "unknown_intent_targets": [1, 3],
        })

    def test_outside_combat_handoffs_and_game_over(self):
        for screen, phase, area in (
            ("EVENT", "EVENT", "event"),
            ("SHOP_ROOM", "COMPLETE", "event"),
            ("SHOP_SCREEN", "COMPLETE", "deckbuilding"),
            ("COMBAT_REWARD", "COMPLETE", "event"),
            ("REST", "INCOMPLETE", "event"),
        ):
            with self.subTest(screen=screen):
                self.assertEqual(decision_context({"screen_type": screen, "room_phase": phase}, [])["area"], area)
        self.assertIsNone(decision_context({"screen_type": "GAME_OVER", "room_phase": "COMBAT"}, []))
