from unittest import TestCase

from local_policy import choose_action
from heart_policy import choice_features, trained_choice


def state_for(screen, area, labels, **fields):
    return {
        "class": "IRONCLAD", "ready_for_command": True, "act": 1, "floor": 6,
        "screen_type": screen, "actions": [{"action": "choose", "index": i, "label": label}
                                           for i, label in enumerate(labels)],
        "decision": {"area": area, "context": {}}, **fields,
    }


class RunStrategyTest(TestCase):
    def test_library_reads_only_when_offered_card_beats_healing(self):
        cards = [{"id": f"neutral{i}"} for i in range(20)]
        state = state_for("EVENT", "event", ["阅读", "睡觉"], act=2, floor=24,
                          current_hp=58, max_hp=75, ascension_level=20,
                          screen_state={"event_id": "The Library", "library_cards": cards})
        state["decision"]["context"]["deck"] = {"cards": [{"id": "Strike_R", "copies": 5}]}
        self.assertEqual(choose_action(state, {})[0]["index"], 1)
        cards[0] = {"id": "Immolate", "cost": 2}
        self.assertEqual(choose_action(state, {})[0]["index"], 0)

    def test_living_wall_uses_same_prediction_for_event_and_target(self):
        outcomes = {"Strike_R": {"id": "Clash"}, "Defend_R": {"id": "Immolate", "cost": 2}}
        state = state_for("EVENT", "event", ["遗忘", "改变", "成长"], ascension_level=20,
                          screen_state={"event_id": "Living Wall", "transform_cards": outcomes})
        cards = [{"id": key, "name": key, "copies": 4, "type": "SKILL", "upgrades": 0} for key in outcomes]
        state["decision"]["context"]["deck"] = {"cards": cards}
        self.assertEqual(choose_action(state, {})[0]["index"], 1)
        state.update(screen_type="GRID", actions=state["actions"][:2])
        state["decision"]["area"] = "deckbuilding"
        state["screen_state"].update(for_transform=True, cards=cards)
        self.assertEqual(choose_action(state, {})[0]["index"], 1)

    def test_chinese_neow_offer_with_cost_is_not_a_free_upgrade(self):
        state = state_for("EVENT", "event", ["失去 24 生命。升级一张牌", "最大生命值 +8"],
                          screen_state={"event_id": "Neow Event"})
        self.assertEqual(choose_action(state, {})[0]["index"], 1)

    def test_actual_health_overrides_frequent_rest_or_smith(self):
        state = state_for("REST", "event", ["rest", "smith"], current_hp=79, max_hp=80)
        model = {"event": {"IRONCLAD/REST": {"choose:rest": [80, 80]}}}
        self.assertEqual(choose_action(state, model)[0]["token"], "choose:smith")
        state["current_hp"] = 16
        model["event"]["IRONCLAD/REST"] = {"choose:smith": [80, 80]}
        self.assertEqual(choose_action(state, model)[0]["token"], "choose:rest")

    def test_upgrade_uses_grid_order_and_confirms(self):
        state = state_for("GRID", "deckbuilding", ["打击", "震荡波"], screen_state={"for_upgrade": True,
                          "cards": [{"id": "Strike_R", "name": "打击", "rarity": "BASIC"},
                                    {"id": "Shockwave", "name": "震荡波"}]})
        self.assertEqual(choose_action(state, {})[0]["index"], 1)
        state["screen_state"]["confirm_up"] = True
        state["actions"] = [{"action": "cancel"}, {"action": "confirm"}]
        self.assertEqual(choose_action(state, {})[0]["action"], "confirm")

    def test_exhaust_synergy_changes_the_same_reward(self):
        card = {"id": "Dark Embrace", "cost": 2}
        state = state_for("CARD_REWARD", "deckbuilding", ["黑暗之拥", "bowl"],
                          screen_state={"cards": [card], "bowl_available": True}, floor=4)
        state["actions"].append({"action": "skip"})
        cards = [{"id": "Defend_R", "copies": 4}]
        state["decision"]["context"]["deck"] = {"cards": cards}
        self.assertEqual(choose_action(state, {})[0]["token"], "choose:bowl")
        cards.append({"id": "Corruption", "copies": 1})
        self.assertEqual(choose_action(state, {})[0]["token"], "card:Dark Embrace")

    def test_shop_maps_affordable_stock_and_can_leave(self):
        state = state_for("SHOP_SCREEN", "deckbuilding", ["格挡药水"], gold=65, potions=[{"id": "Potion Slot"}],
                          screen_state={"cards": [{"name": "无谋冲锋", "price": 80}],
                                        "potions": [{"id": "Block Potion", "name": "格挡药水", "price": 50}]})
        state["actions"].append({"action": "leave"})
        self.assertEqual(choose_action(state, {})[0]["index"], 0)
        state["potions"][0]["id"] = "Block Potion"
        self.assertEqual(choose_action(state, {})[0]["action"], "leave")

    def test_emerald_key_and_localized_boss_relics(self):
        reward = state_for("COMBAT_REWARD", "event", ["emerald_key"], potions=[],
                           screen_state={"rewards": [{"reward_type": "EMERALD_KEY"}]})
        reward["actions"].append({"action": "proceed"})
        self.assertEqual(choose_action(reward, {})[0]["token"], "choose:emerald_key")
        boss = state_for("BOSS_REWARD", "event", ["天鹅绒颈圈", "符文圆顶", "痛楚印记"],
                         screen_state={"relics": [{"id": "Velvet Choker"}, {"id": "Runic Dome"},
                                                  {"id": "Mark of Pain"}]})
        self.assertEqual(choose_action(boss, {})[0]["index"], 1)

    def test_a20_heart_requires_sapphire_and_burning_elite_route(self):
        state = state_for("COMBAT_REWARD", "event", ["gold", "sapphire_key"], ascension_level=20,
                          keys={"emerald": True, "sapphire": False, "ruby": False},
                          screen_state={"rewards": [{"reward_type": "GOLD"}, {"reward_type": "SAPPHIRE_KEY"}]})
        self.assertEqual(choose_action(state, {})[0]["token"], "choose:sapphire_key")
        route = state_for("MAP", "route", ["x=0", "x=1"], ascension_level=20, act=3,
                          keys={"emerald": False, "sapphire": True, "ruby": True},
                          current_hp=70, max_hp=80, gold=0,
                          decision={"area": "route", "context": {"branches": [
                              {"index": 0, "node": {"symbol": "M"}, "paths": ["M"]},
                              {"index": 1, "node": {"symbol": "M"}, "nearest_rooms": {"burning_elite": 3},
                               "paths": ["MER"]},
                          ]}})
        self.assertEqual(choose_action(route, {})[0]["index"], 1)

    def test_trained_policy_ranks_by_current_phase_and_hp(self):
        model = {"camp": {"rest": 1, "smith": -1}, "cards": {}}
        state = state_for("REST", "event", ["rest", "smith"], ascension_level=20, current_hp=20, max_hp=80)
        options = [{"action": "choose", "token": "choose:rest"},
                   {"action": "choose", "token": "choose:smith"}]
        self.assertEqual(trained_choice(state, options, model)["token"], "choose:rest")
        features = choice_features("camp", "recall", "IRONCLAD", 49, .5)
        self.assertEqual(features["recall/last"], 1)
