from unittest import TestCase

from expert_policy import comparison_votes, fit_expert, matches, preferred_token, validate_example
from local_policy import choose_action


class ExpertPolicyTest(TestCase):
    def setUp(self):
        self.state = {
            "in_game": True, "ready_for_command": True, "class": "WATCHER", "floor": 5,
            "ascension_level": 20, "screen_type": "CARD_REWARD", "decision": {"area": "deckbuilding"},
            "screen_state": {"cards": [{"id": "Card A"}, {"id": "Card B"}]},
            "actions": [{"action": "choose", "index": 0}, {"action": "choose", "index": 1}, {"action": "skip"}],
        }
        self.ruleset = {
            "area": "deckbuilding", "character": "WATCHER", "screen": "CARD_REWARD", "mode": "SL",
            "when": {"floor": {"max": 8}, "ascension_level": 20}, "source": "https://example.com/guide",
            "options": ["card:Card A", "skip"], "picked": "card:Card A", "group": "example",
            "reason": "Illustrative preference.", "evidence": "advice",
        }

    def test_policy_overrides_only_for_the_selected_mode_and_context(self):
        model = {"deckbuilding": {"WATCHER/CARD_REWARD": {"skip": [10, 10]}}}
        rules = fit_expert([self.ruleset])

        pick, source = choose_action(self.state, model, (rules, {"NoSL"}))
        self.assertEqual((pick["token"], source), ("skip", "learned"))
        pick, source = choose_action(self.state, model, (rules, {"SL"}))
        self.assertEqual((pick["token"], source), ("card:Card A", "expert"))
        pick, source = choose_action({**self.state, "floor": 11}, model, (rules, {"SL"}))
        self.assertEqual((pick["token"], source), ("skip", "learned"))

    def test_missing_context_unavailable_options_and_conflicts_abstain(self):
        rows = [self.ruleset, {**self.ruleset, "picked": "skip", "group": "different"}]
        votes = comparison_votes(fit_expert(rows), "WATCHER", "deckbuilding", "CARD_REWARD",
                                 {"floor": 5, "ascension_level": 20}, {"card:Card A", "skip"}, {"SL"})
        self.assertIsNone(preferred_token(votes, {"card:Card A", "skip"}, "skip"))
        self.assertIsNone(choose_action(self.state, {}, (fit_expert([self.ruleset]), {"SL"})))
        self.assertFalse(matches({"deck_cards": ["Claw"]}, {"deck_cards": {"contains": "Claw", "count_min": 2}}))
        self.assertFalse(matches({}, {"deck_cards": {"none": ["Claw"]}}))

    def test_seen_footage_requires_timestamp(self):
        validate_example(self.ruleset)
        with self.assertRaisesRegex(ValueError, "timestamp"):
            validate_example({**self.ruleset, "evidence": "observed"})
