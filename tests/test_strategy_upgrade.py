from unittest import TestCase
from unittest.mock import Mock, patch

from agent import autoplay
from heart_policy import choice_features, context_from_state
from local_policy import choose_action
from run_strategy import boss_relic_score, card_value, path_score, shop_score
from train_heart import reconstruct_state_at_floor


def make_state(screen, area, labels, **fields):
    return {
        "class": "IRONCLAD",
        "ready_for_command": True,
        "act": 1,
        "floor": 6,
        "current_hp": 65,
        "max_hp": 75,
        "gold": 120,
        "ascension_level": 20,
        "relics": [{"id": "Burning Blood"}],
        "potions": [{"id": "Potion Slot"}, {"id": "Potion Slot"}],
        "screen_type": screen,
        "actions": [{"action": "choose", "index": i, "label": label} for i, label in enumerate(labels)],
        "decision": {"area": area, "context": {}},
        **fields,
    }


class StrategyUpgradeTest(TestCase):
    def test_snecko_eye_boosts_high_cost_and_penalizes_zero_cost(self):
        deck = {"cards": [{"id": "Strike_R", "copies": 5}, {"id": "Defend_R", "copies": 4}, {"id": "Bash", "copies": 1}]}
        base = make_state("CARD_REWARD", "deckbuilding", [], act=2, floor=20, decision={"area": "deckbuilding", "context": {"deck": deck}})
        snecko = {**base, "relics": [{"id": "Burning Blood"}, {"id": "Snecko Eye"}]}

        bludgeon = {"id": "Bludgeon", "cost": 3, "type": "ATTACK"}
        anger = {"id": "Anger", "cost": 0, "type": "ATTACK"}
        self.assertGreater(card_value(snecko, bludgeon), card_value(base, bludgeon) + 1.5)
        self.assertLess(card_value(snecko, anger), card_value(base, anger) - 0.8)

    def test_dead_branch_and_corruption_synergy(self):
        deck = {"cards": [{"id": "Strike_R", "copies": 4}, {"id": "Defend_R", "copies": 4, "type": "SKILL"}]}
        plain = make_state("CARD_REWARD", "deckbuilding", [], act=2, floor=20, decision={"area": "deckbuilding", "context": {"deck": deck}})
        branch = {**plain, "relics": [{"id": "Burning Blood"}, {"id": "Dead Branch"}]}
        corruption = {"id": "Corruption", "cost": 3, "type": "POWER"}
        self.assertGreater(card_value(branch, corruption), card_value(plain, corruption) + 4.0)

    def test_boss_relic_avoids_snecko_pyramid_trap(self):
        deck = {"cards": [{"id": "Strike_R", "copies": 5, "cost": 1}]}
        state = make_state(
            "BOSS_REWARD",
            "event",
            ["符文金字塔", "召唤铃铛"],
            relics=[{"id": "Snecko Eye"}],
            screen_state={"relics": [{"id": "Runic Pyramid"}, {"id": "Calling Bell"}]},
            decision={"area": "event", "context": {"deck": deck}},
        )
        self.assertLess(boss_relic_score(state, {"action": "choose", "index": 0}), 0)
        self.assertEqual(choose_action(state, {})[0]["index"], 1)

    def test_act1_boss_awareness_shifts_drafting(self):
        deck = {"cards": [{"id": "Strike_R", "copies": 5}, {"id": "Defend_R", "copies": 4}, {"id": "Bash", "copies": 1}]}
        slime = make_state("CARD_REWARD", "deckbuilding", [], floor=4, act_boss="Slime Boss", decision={"area": "deckbuilding", "context": {"deck": deck}})
        guardian = {**slime, "act_boss": "The Guardian"}
        self.assertGreater(card_value(slime, {"id": "Whirlwind", "cost": -1, "type": "ATTACK"}),
                           card_value(guardian, {"id": "Whirlwind", "cost": -1, "type": "ATTACK"}))
        self.assertGreater(card_value(guardian, {"id": "Flame Barrier", "cost": 2, "type": "SKILL"}),
                           card_value(slime, {"id": "Flame Barrier", "cost": 2, "type": "SKILL"}))

    def test_shop_values_expanded_relics_and_potions(self):
        deck = {"cards": [{"id": "Strike_R", "copies": 5}, {"id": "Corruption", "copies": 1}]}
        state = make_state(
            "SHOP_SCREEN",
            "deckbuilding",
            ["枯木树枝", "leave"],
            gold=320,
            screen_state={
                "relics": [{"id": "Dead Branch", "name": "枯木树枝", "price": 290}],
                "cards": [],
                "potions": [],
            },
            decision={"area": "deckbuilding", "context": {"deck": deck}},
        )
        state["actions"][1] = {"action": "leave"}
        self.assertGreater(shop_score(state, {"action": "choose", "index": 0, "token": "choose:枯木树枝"}), 0)
        self.assertEqual(choose_action(state, {})[0]["index"], 0)

    def test_combat_history_dynamically_adjusts_route_risk(self):
        deck = {"cards": [{"id": "Strike_R", "copies": 5}, {"id": "Carnage", "copies": 2}, {"id": "Shrug It Off", "copies": 2}]}
        base_state = make_state(
            "MAP",
            "route",
            ["x=0", "x=1"],
            floor=5,
            current_hp=42,
            max_hp=75,
            decision={"area": "route", "context": {"deck": deck}},
        )
        crushing = {**base_state, "decision": {"area": "route", "context": {
            "deck": deck,
            "combat_history": [{"act": 1, "floor": 4, "room_type": "MonsterRoomElite", "hp_loss": 2}],
        }}}
        bleeding = {**base_state, "decision": {"area": "route", "context": {
            "deck": deck,
            "combat_history": [{"act": 1, "floor": 4, "room_type": "MonsterRoomElite", "hp_loss": 38}],
        }}}
        self.assertGreater(path_score(crushing, "EMR"), path_score(bleeding, "EMR"))

    def test_mind_bloom_prefers_war_over_mark_of_the_bloom(self):
        state = make_state(
            "EVENT",
            "event",
            ["我即战争", "我即觉醒", "我即富有"],
            act=3,
            floor=40,
            current_hp=55,
            max_hp=75,
            screen_state={"event_id": "MindBloom"},
            decision={"area": "event", "context": {"deck": {"cards": []}}},
        )
        self.assertEqual(choose_action(state, {})[0]["index"], 0)

    def test_pantograph_avoids_unnecessary_boss_rest(self):
        state = make_state(
            "REST",
            "event",
            ["rest", "smith"],
            floor=15,
            current_hp=40,
            max_hp=80,
            relics=[{"id": "Burning Blood"}, {"id": "Pantograph"}],
        )
        # 40 + 25 = 65/80 (81% HP entering boss): rest_rule should NOT force rest.
        models = {"a20_heart": {"cards": {}, "camp": {"smith": 2, "rest": -1}}}
        choice, _ = choose_action(state, models)
        self.assertEqual(choice["token"], "choose:smith")

    def test_reconstruct_state_and_deck_aware_heart_features(self):
        run = {
            "character_chosen": "IRONCLAD",
            "ascension_level": 20,
            "neow_bonus_log": {"relicsObtained": ["Dead Branch"]},
            "card_choices": [{"floor": 1, "picked": "Corruption", "not_picked": ["Clash"]}],
            "items_purged": ["Strike_R"],
            "items_purged_floors": [3],
            "relics_obtained": [{"floor": 4, "key": "Vajra"}],
            "boss_relics": [],
            "damage_taken": [{"floor": 16, "enemies": "Slime Boss"}],
        }
        ctx = reconstruct_state_at_floor(run, 5)
        self.assertEqual(ctx["deck"]["Corruption"], 1)
        self.assertEqual(ctx["deck"]["Strike_R"], 4)
        self.assertIn("Dead Branch", ctx["relics"])
        self.assertEqual(ctx["act_boss"], "Slime Boss")

        feats = choice_features("cards", "card:Feel No Pain", "IRONCLAD", 5, deck_context=ctx)
        self.assertEqual(feats["syn/exhaust"], 1)
        self.assertEqual(feats["fills/IRONCLAD/block"], 1)
        self.assertEqual(feats["boss/Slime Boss/block"], 1)

    def test_autoplay_records_combat_history_into_next_decision_context(self):
        combat = {
            "in_game": True, "state_id": "s1", "seed": 9, "class": "IRONCLAD", "act": 1, "floor": 4,
            "room_type": "MonsterRoom", "room_phase": "COMBAT", "screen_type": "NONE",
            "ready_for_command": True, "current_hp": 60, "max_hp": 75,
        }
        after = {
            "in_game": True, "state_id": "s2", "seed": 9, "class": "IRONCLAD", "act": 1, "floor": 4,
            "room_type": "MonsterRoom", "room_phase": "COMPLETE", "screen_type": "MAP",
            "ready_for_command": True, "current_hp": 48, "max_hp": 75,
            "actions": [{"action": "choose", "index": 0, "label": "x=0"}],
            "decision": {"area": "route", "context": {"branches": []}},
        }
        seen_history = []

        def fake_choose(state, models, expert=None):
            seen_history.append(state["decision"]["context"].get("combat_history"))
            return {"action": "choose", "index": 0, "token": "room:M"}, "rules"

        client, engine = Mock(), Mock()
        client.get_state.side_effect = [combat, after]
        client.act.return_value = {**after, "state_id": "s3", "screen_type": "GAME_OVER"}
        with patch("agent.choose_action", side_effect=fake_choose), patch("agent.sleep"):
            autoplay(client, {}, 5, False, combat_engine=engine)
        self.assertEqual(seen_history, [[{"act": 1, "floor": 4, "room_type": "MonsterRoom", "hp_loss": 12}]])
