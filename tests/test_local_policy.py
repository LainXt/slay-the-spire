from unittest import TestCase

from agent import autoplay
from bench_examples import bench_decision
from local_policy import choose_action, decision_keys
from train_policy import fit


class LocalPolicyTest(TestCase):
    def test_route_prefers_campfire_before_elite_at_low_health(self):
        state = {
            "ready_for_command": True, "class": "IRONCLAD", "screen_type": "MAP", "floor": 7,
            "act": 1, "current_hp": 26, "max_hp": 80, "gold": 40,
            "actions": [{"action": "choose", "index": 0, "label": "x=0"},
                        {"action": "choose", "index": 1, "label": "x=1"}],
            "decision": {"area": "route", "context": {"branches": [
                {"index": 0, "node": {"symbol": "M"}, "paths": ["MERN"]},
                {"index": 1, "node": {"symbol": "M"}, "paths": ["MREN"]},
            ]}},
        }
        self.assertEqual(choose_action(state, {})[0]["index"], 1)

    def test_rewards_balance_immediate_damage_and_skip_when_filled(self):
        offered = [{"id": "Wild Strike", "cost": 1}, {"id": "Limit Break", "cost": 1}, {"id": "Clash", "cost": 0}]
        state = {
            "ready_for_command": True, "class": "IRONCLAD", "screen_type": "CARD_REWARD", "floor": 3,
            "act": 1, "ascension_level": 20,
            "screen_state": {"cards": offered, "skip_available": True},
            "actions": [{"action": "choose", "index": i} for i in range(len(offered))] + [{"action": "skip"}],
        }
        deck = {"size": 11, "cards": [{"id": "Strike_R", "copies": 5}, {"id": "Defend_R", "copies": 4},
                                     {"id": "Bash", "copies": 1}, {"id": "AscendersBane", "copies": 1}]}
        state["decision"] = {"area": "deckbuilding", "context": {"deck": deck}}
        model = {"deckbuilding": {"IRONCLAD/CARD_REWARD": {"card:Limit Break": [80, 80], "skip": [0, 80]}}}
        self.assertEqual(choose_action(state, model)[0]["token"], "card:Wild Strike")
        deck["cards"].extend(({"id": "Carnage", "copies": 2}, {"id": "Pommel Strike", "copies": 2}))
        deck["size"] += 4
        self.assertEqual(choose_action(state, model)[0]["token"], "skip")

    def test_training_and_autoplay_use_the_same_choices(self):
        state = {
            "state_id": "reward", "in_game": True, "ready_for_command": True,
            "class": "IRONCLAD", "floor": 4, "screen_type": "CARD_REWARD",
            "screen_state": {"cards": [{"id": "Shrug It Off"}, {"id": "Clash"}], "skip_available": True},
            "decision": {"area": "deckbuilding"},
            "actions": [{"action": "choose", "index": 0}, {"action": "choose", "index": 1}, {"action": "skip"}],
        }
        keys = decision_keys(state)
        options = {"card:Shrug It Off", "card:Clash", "skip"}
        samples = [("deckbuilding", str(i), keys, options, "card:Shrug It Off") for i in range(8)]
        self.assertIsNone(choose_action(state, {}))
        sent = []

        class Game:
            def get_state(self):
                return state

            def act(self, state_id, **action):
                sent.append((state_id, action))
                return {**state, "state_id": "end", "screen_type": "GAME_OVER"}

        result = autoplay(Game(), {"deckbuilding": fit(samples)}, 10, False)
        self.assertEqual(sent, [("reward", {"action": "choose", "index": 0})])
        self.assertEqual(result["steps"], 1)

    def test_combat_report_maps_wire_index_to_live_target_features(self):
        report = """<run>IRONCLAD (ascension 0) | act 1 floor 1 | HP 80/80</run>
turn 1 | energy 3 | block 0
enemy[0] Jaw Worm 30/40 | intent ATTACK 11x1
hand[0] Defend (1)
hand[1] Strike (1) [needs target]
hand[2] Bash (2) [needs target] [unplayable]"""
        area, keys, options, chosen = bench_decision(report, "COMBAT", "play 2 0")
        self.assertEqual(area, "combat")
        self.assertEqual(keys[1], "IRONCLAD/NONE/starter/attack/3")
        self.assertEqual(chosen, "card:Strike_R:attack:high")
        self.assertNotIn("card:Bash:attack:high", options)
        self.assertIsNone(bench_decision(report.replace("Defend (1)", "Flex (0)"), "COMBAT", "play 2 0"))

    def test_autoplay_continues_past_a_card_reward_that_skip_does_not_remove(self):
        reward = {
            "state_id": "reward", "in_game": True, "ready_for_command": True,
            "class": "IRONCLAD", "floor": 4, "screen_type": "COMBAT_REWARD",
            "decision": {"area": "event"}, "potions": [{"id": "Fire Potion"}],
            "actions": [{"action": "choose", "index": 0, "label": "card"},
                        {"action": "choose", "index": 1, "label": "potion"}, {"action": "proceed"}],
        }
        picker = {**reward, "state_id": "picker", "screen_type": "CARD_REWARD", "decision": {"area": "deckbuilding"},
                  "screen_state": {"cards": [{"id": "Clash"}], "skip_available": True},
                  "actions": [{"action": "choose", "index": 0, "label": "Clash"}, {"action": "skip"}]}
        models = {"deckbuilding": {"IRONCLAD/CARD_REWARD": {"skip": [8, 8], "card:Clash": [0, 8]}}}
        sent = []

        class Game:
            def get_state(self):
                return reward

            def act(self, state_id, **action):
                sent.append((state_id, action))
                return {
                    "reward": picker,
                    "picker": {**reward, "state_id": "returned"},
                    "returned": {**reward, "state_id": "end", "screen_type": "GAME_OVER"},
                }[state_id]

        autoplay(Game(), models, 10, False)
        self.assertEqual(sent, [("reward", {"action": "choose", "index": 0}),
                                ("picker", {"action": "skip"}), ("returned", {"action": "proceed"})])

    def test_local_policy_never_plays_a_combat_potion_even_with_old_weights(self):
        state = {
            "ready_for_command": True, "class": "IRONCLAD", "screen_type": "NONE", "current_hp": 16, "max_hp": 80,
            "decision": {"area": "combat", "context": {"visible_attack_damage_before_block": 12}},
            "combat": {"player": {"energy": 0, "block": 0}, "hand": [], "turn": 1, "monsters": [
                {"is_gone": False, "half_dead": False, "current_hp": 25, "block": 0, "intent": "ATTACK"},
                {"is_gone": False, "half_dead": False, "current_hp": 5, "block": 0, "intent": "ATTACK"},
            ]},
            "potions": [{"id": "Fire Potion"}],
            "actions": [{"action": "use_potion", "index": 0, "target_indices": [0, 1]}, {"action": "end_turn"}],
        }
        models = {"combat": {"IRONCLAD/NONE/general": {"end_turn": [20, 20]}}}
        self.assertIsNone(choose_action(state, models))
