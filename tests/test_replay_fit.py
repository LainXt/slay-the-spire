import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from fit_replays import fit_pairs
from heart_policy import choice_features, linear_score


class ReplayFitTest(TestCase):
    def test_fit_requires_matched_resources_and_one_unused_seed(self):
        opening = {"floor": 3, "class": "IRONCLAD", "seed": 42, "ascension_level": 20,
                   "current_hp": 55, "max_hp": 75, "gold": 99, "keys": {}, "potions": [], "relics": [],
                   "decision": {"area": "deckbuilding", "context": {"deck": {"cards": []}}},
                   "screen_type": "CARD_REWARD", "screen_state": {"skip_available": True,
                   "cards": [{"id": "Anger", "upgrades": 0}]}}
        fight = {**opening, "floor": 4, "screen_type": "NONE", "room_type": "MonsterRoom",
                 "combat": {"monsters": [{"id": "JawWorm", "max_hp": 40}]}}
        model = {"cards": {}, "test_seed_ids": []}
        with TemporaryDirectory() as temp:
            def write(name, token, hp, gold=99):
                path = Path(temp) / name
                rows = [{"kind": "choice", "state": opening, "token": token, "action": {"index": 0}},
                        {"kind": "fight", "state": {**fight, "current_hp": hp, "gold": gold}}]
                path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
                return path

            left = write("a", "card:Anger", 50)
            right = write("b", "skip", 42)
            pair = [left, right, 3, 4]
            fitted = fit_pairs(model, [pair])
            score = lambda t: linear_score(fitted["cards"], choice_features("cards", t, "IRONCLAD", 3))
            self.assertGreater(score("card:Anger"), score("skip"))
            for parent in (fitted, {**model, "test_seed_ids": ["42"]}):
                with self.assertRaisesRegex(ValueError, "seed"):
                    fit_pairs(parent, [pair])
            write("b", "skip", 42, 100)
            with self.assertRaisesRegex(ValueError, "resources"):
                fit_pairs(model, [pair])
