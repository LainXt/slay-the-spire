from unittest import TestCase
from unittest.mock import Mock, patch

from agent import ClientError, solve_fight
from engine_combat import CombatStopped
from local_policy import choose_action, combat_selection_action, fallback_action
from run_strategy import boss_relic_score


class ReliabilityTest(TestCase):
    def test_solve_fight_retries_when_solver_stops_mid_fight(self):
        combat = {
            "in_game": True,
            "state_id": "s1",
            "floor": 6,
            "room_phase": "COMBAT",
            "screen_type": "NONE",
            "ready_for_command": True,
            "combat": {"turn": 1, "player": {"current_hp": 70, "block": 0, "energy": 3}, "hand": [], "monsters": []},
        }
        reward = {**combat, "room_phase": "COMPLETE", "screen_type": "COMBAT_REWARD", "decision": {"area": "event"}}
        client, engine = Mock(), Mock()
        engine.run_fight.side_effect = [CombatStopped("The in-game solver stopped before the battle finished."), None]
        client.get_state.side_effect = [combat, combat, reward]
        with patch("agent.sleep"):
            result = solve_fight(client, combat, engine)
        self.assertEqual(result["screen_type"], "COMBAT_REWARD")
        self.assertEqual([call.args for call in engine.run_fight.call_args_list], [(6,), (6,)])

    def test_solve_fight_stops_after_two_stuck_handoffs(self):
        combat = {
            "in_game": True,
            "state_id": "s1",
            "floor": 6,
            "room_phase": "COMBAT",
            "screen_type": "NONE",
            "ready_for_command": True,
            "combat": {"turn": 1, "player": {"current_hp": 70, "block": 0, "energy": 3}, "hand": [], "monsters": []},
        }
        client, engine = Mock(), Mock()
        engine.run_fight.side_effect = CombatStopped("stopped")
        client.get_state.return_value = combat
        with patch("agent.sleep"), self.assertRaisesRegex(ClientError, "without making a move"):
            solve_fight(client, combat, engine)
        self.assertEqual(engine.run_fight.call_count, 2)

    def test_combat_hand_select_picks_status_first_then_confirms(self):
        base = {
            "ready_for_command": True,
            "room_phase": "COMBAT",
            "screen_type": "HAND_SELECT",
            "actions": [
                {"action": "choose", "index": 0, "label": "Strike"},
                {"action": "choose", "index": 1, "label": "Wound"},
                {"action": "confirm"},
            ],
        }
        with_junk = {
            **base,
            "screen_state": {
                "can_pick_zero": True,
                "max_cards": 99,
                "selected": [],
                "hand": [
                    {"id": "Strike_R", "type": "ATTACK", "rarity": "BASIC"},
                    {"id": "Wound", "type": "STATUS"},
                ],
            },
        }
        self.assertEqual(combat_selection_action(with_junk), {"action": "choose", "index": 1, "token": "card:Wound"})

        without_junk = {
            **base,
            "actions": [{"action": "choose", "index": 0, "label": "Strike"}, {"action": "confirm"}],
            "screen_state": {
                "can_pick_zero": True,
                "max_cards": 99,
                "selected": [],
                "hand": [{"id": "Strike_R", "type": "ATTACK", "rarity": "BASIC"}],
            },
        }
        self.assertEqual(combat_selection_action(without_junk)["action"], "confirm")

    def test_combat_card_reward_picks_rare_over_common(self):
        state = {
            "ready_for_command": True,
            "room_phase": "COMBAT",
            "screen_type": "CARD_REWARD",
            "screen_state": {
                "cards": [
                    {"id": "Panacea", "rarity": "COMMON", "type": "SKILL", "cost": 0},
                    {"id": "Apotheosis", "rarity": "RARE", "type": "SKILL", "cost": 2},
                ]
            },
            "actions": [
                {"action": "choose", "index": 0, "label": "Panacea"},
                {"action": "choose", "index": 1, "label": "Apotheosis"},
            ],
        }
        choice = combat_selection_action(state)
        self.assertEqual(choice, {"action": "choose", "index": 1, "token": "card:Apotheosis"})

    def test_fallback_action_handles_event_grid_and_empty_or_potion_only(self):
        event = {
            "ready_for_command": True,
            "screen_type": "EVENT",
            "actions": [{"action": "leave"}],
        }
        self.assertEqual(fallback_action(event)["action"], "leave")

        grid = {
            "ready_for_command": True,
            "screen_type": "GRID",
            "screen_state": {
                "for_purge": True,
                "num_cards": 1,
                "selected_cards": [],
                "cards": [
                    {"id": "Offering", "type": "SKILL", "rarity": "RARE"},
                    {"id": "Strike_R", "type": "ATTACK", "rarity": "BASIC"},
                ],
            },
            "actions": [
                {"action": "choose", "index": 0, "label": "Offering"},
                {"action": "choose", "index": 1, "label": "Strike"},
            ],
        }
        self.assertEqual(fallback_action(grid), {"action": "choose", "index": 1, "token": "card:Strike_R"})

        self.assertIsNone(fallback_action({"ready_for_command": True, "screen_type": "EVENT", "actions": []}))
        self.assertIsNone(fallback_action({
            "ready_for_command": True,
            "screen_type": "EVENT",
            "actions": [{"action": "use_potion", "index": 0, "label": "Fire Potion"}],
        }))

    def test_a20_card_reward_uses_deck_aware_scoring_not_blind_learned(self):
        offered = [
            {"id": "Wild Strike", "cost": 1},
            {"id": "Limit Break", "cost": 1},
            {"id": "Clash", "cost": 0},
        ]
        deck = {
            "size": 11,
            "cards": [
                {"id": "Strike_R", "copies": 5},
                {"id": "Defend_R", "copies": 4},
                {"id": "Bash", "copies": 1},
                {"id": "AscendersBane", "copies": 1},
            ],
        }
        state = {
            "ready_for_command": True,
            "class": "IRONCLAD",
            "screen_type": "CARD_REWARD",
            "floor": 3,
            "act": 1,
            "ascension_level": 20,
            "current_hp": 70,
            "max_hp": 75,
            "screen_state": {"cards": offered, "skip_available": True},
            "actions": [{"action": "choose", "index": i} for i in range(len(offered))] + [{"action": "skip"}],
            "decision": {"area": "deckbuilding", "context": {"deck": deck}},
        }
        models = {"a20_heart": {"cards": {"card/Clash": 5}, "camp": {}}}
        choice, source = choose_action(state, models)
        self.assertEqual(source, "rules")
        self.assertEqual(choice["token"], "card:Wild Strike")

    def test_rest_rule_overrides_camp_model_before_boss(self):
        state = {
            "ready_for_command": True,
            "class": "IRONCLAD",
            "screen_type": "REST",
            "floor": 15,
            "act": 1,
            "ascension_level": 20,
            "current_hp": 45,
            "max_hp": 80,
            "relics": [],
            "actions": [
                {"action": "choose", "index": 0, "label": "rest"},
                {"action": "choose", "index": 1, "label": "smith"},
            ],
            "decision": {"area": "event", "context": {}},
        }
        models = {"a20_heart": {"cards": {}, "camp": {"smith": 10, "rest": -10}}}
        choice, source = choose_action(state, models)
        self.assertEqual(source, "rules")
        self.assertEqual(choice["token"], "choose:rest")

    def test_boss_relic_score_returns_number_for_unknown_relic(self):
        state = {
            "screen_state": {"relics": [{"id": "SomeNewOrUnlistedRelic"}]},
            "decision": {"context": {"deck": {"cards": []}}},
        }
        score = boss_relic_score(state, {"action": "choose", "index": 0})
        self.assertIsInstance(score, (int, float))
