from pathlib import Path
import tempfile
from unittest import TestCase

from canonical_ids import (
    CARD_ID_ALIASES, RELIC_ID_ALIASES, canonical_boss_id, canonical_card_base,
    canonical_card_id, canonical_relic_id,
)
import combat_policy
import heart_policy
from local_policy import DEFAULT_POLICY_DIR
from rl.combat_net import COMBAT_GLOBAL_DIM, HAND_ITEM_DIM, MONSTER_ITEM_DIM, encode_combat_state
from rl.encoder import encode_decision
from rl.model import OutOfCombatNet
from rl.policy import RLPolicy
from rl.schema import GLOBAL_DIM, boss_id
import run_strategy
from train_heart import reconstruct_state_at_floor


class CanonicalIdAndAuditTest(TestCase):
    def test_no_legacy_display_names_or_placeholders_in_strategy_tables(self):
        forbidden_cards = set(CARD_ID_ALIASES) | {"Calm", "Miracle", "Plasma", "Scry"}
        # `Miracle` IS a real generated card in combat (for Watcher), only forbidden in deckbuilding ROLE_CARDS!
        deckbuilding_forbidden = set(CARD_ID_ALIASES) | {"Calm", "Miracle", "Plasma", "Scry"}
        for role, cards in run_strategy.ROLE_CARDS.items():
            overlap = cards & deckbuilding_forbidden
            self.assertEqual(overlap, set(), f"ROLE_CARDS[{role!r}] contains invalid/legacy IDs: {overlap}")
        for name, table in (
            ("STRONG", run_strategy.STRONG),
            ("LOW_VALUE", run_strategy.LOW_VALUE),
            ("UPGRADE_TIERS", set(run_strategy.UPGRADE_TIERS)),
            ("DISCARD_PAYOFFS", run_strategy.DISCARD_PAYOFFS),
            ("DEFECT_ZERO_COST", run_strategy.DEFECT_ZERO_COST),
            ("WRATH_ENTRIES", run_strategy.WRATH_ENTRIES),
            ("CALM_ENTRIES", run_strategy.CALM_ENTRIES),
            ("STANCE_PAYOFFS", run_strategy.STANCE_PAYOFFS),
            ("SCRY_CARDS", run_strategy.SCRY_CARDS),
            ("heart_policy.SILENT_DISCARD", heart_policy.SILENT_DISCARD),
            ("heart_policy.WATCHER_STANCE", heart_policy.WATCHER_STANCE),
            ("heart_policy.WATCHER_SCRY", heart_policy.WATCHER_SCRY),
            ("combat_policy.SETUP_POWERS", set(combat_policy.SETUP_POWERS)),
            ("combat_policy.WRATH_ENTRY", combat_policy.WRATH_ENTRY),
            ("combat_policy.WRATH_EXIT", combat_policy.WRATH_EXIT),
            ("combat_policy.KNOWN_DAMAGE", set(combat_policy.KNOWN_DAMAGE)),
        ):
            overlap = table & (forbidden_cards - {"Miracle"})
            self.assertEqual(overlap, set(), f"{name} contains legacy display names: {overlap}")

        forbidden_relics = set(RELIC_ID_ALIASES)
        self.assertEqual(set(run_strategy.RELIC_SHOP_VALUE) & forbidden_relics, set())
        self.assertEqual(heart_policy.DEFECT_FOCUS & forbidden_relics, set())

    def test_canonical_id_helpers_and_boss_unification(self):
        self.assertEqual(canonical_card_base("Alchemize+"), "Venomology")
        self.assertEqual(canonical_card_id("Alchemize+1"), "Venomology+1")
        self.assertEqual(canonical_card_base("Claw"), "Gash")
        self.assertEqual(canonical_card_base("Rushdown"), "Adaptation")
        self.assertEqual(canonical_relic_id("GoldPlatedCables"), "Cables")
        self.assertEqual(canonical_relic_id("Snecko Skull"), "Snake Skull")
        self.assertEqual(canonical_relic_id("Sacred Bark"), "SacredBark")
        self.assertEqual(canonical_boss_id("Champ"), "The Champ")
        self.assertEqual(canonical_boss_id("Collector"), "The Collector")
        self.assertEqual(canonical_boss_id("Automaton"), "Bronze Automaton")
        self.assertEqual(boss_id("Automaton"), boss_id("Bronze Automaton"))
        self.assertEqual(boss_id("Champ"), boss_id("The Champ"))

    def test_reconstruct_state_adds_starter_relics_boss_swap_and_event_relics(self):
        # 1) Normal Silent run with event Mark of the Bloom + event relic loss
        run_normal = {
            "character_chosen": "THE_SILENT",
            "ascension_level": 20,
            "neow_bonus": "HUNDRED_GOLD",
            "relics": ["Ring of the Snake", "Mark of the Bloom"],
            "event_choices": [
                {"floor": 38, "relics_obtained": ["Mark of the Bloom"]},
                {"floor": 40, "relics_lost": ["Ring of the Snake"]},
            ],
            "damage_taken": [{"floor": 33, "enemies": "Automaton"}],
        }
        ctx35 = reconstruct_state_at_floor(run_normal, 35)
        self.assertIn("Ring of the Snake", ctx35["relics"])
        self.assertNotIn("Mark of the Bloom", ctx35["relics"])
        ctx39 = reconstruct_state_at_floor(run_normal, 39)
        self.assertIn("Mark of the Bloom", ctx39["relics"])
        ctx42 = reconstruct_state_at_floor(run_normal, 42)
        self.assertNotIn("Ring of the Snake", ctx42["relics"])

        # 2) Neow BOSS_RELIC swap on Defect: removes Cracked Core, adds swapped relic
        run_swap = {
            "character_chosen": "DEFECT",
            "ascension_level": 20,
            "neow_bonus": "BOSS_RELIC",
            "relics": ["Nuclear Battery", "Bag of Preparation"],
            "damage_taken": [{"floor": 33, "enemies": "Champ"}],
        }
        ctx10 = reconstruct_state_at_floor(run_swap, 10)
        self.assertIn("Nuclear Battery", ctx10["relics"])
        self.assertNotIn("Cracked Core", ctx10["relics"])
        ctx20 = reconstruct_state_at_floor(run_swap, 20)
        self.assertEqual(ctx20["act_boss"], "The Champ")

    def test_heart_policy_cost_interacted_snecko_and_energy_features(self):
        ctx = {"deck": {"Strike_R": 4, "Defend_R": 4}, "relics": {"Snecko Eye", "Coffee Dripper"}, "act_boss": "Champ"}
        f_high = heart_policy.choice_features("cards", "card:Bludgeon", "IRONCLAD", 20, deck_context=ctx)
        f_zero = heart_policy.choice_features("cards", "card:Anger", "IRONCLAD", 20, deck_context=ctx)
        self.assertEqual(f_high.get("relic/snecko/high"), 1)
        self.assertNotIn("relic/snecko/zero", f_high)
        self.assertEqual(f_zero.get("relic/snecko/zero"), 1)
        self.assertEqual(f_high.get("energy/4plus/high"), 1)
        self.assertEqual(f_high.get("boss/The Champ/damage"), 1)

    def test_combat_policy_plays_core_non_damage_utility_skills(self):
        # Defect Turn 1 with Zap (0 direct damage/block) must play Zap instead of end_turn!
        defect_state = {
            "ready_for_command": True,
            "screen_type": "NONE",
            "class": "DEFECT",
            "act": 1,
            "floor": 1,
            "room_type": "MonsterRoom",
            "current_hp": 75,
            "max_hp": 75,
            "combat": {
                "turn": 1,
                "player": {"current_hp": 75, "max_hp": 75, "block": 0, "energy": 3, "orbs": [], "powers": []},
                "hand": [
                    {"id": "Zap", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False},
                    {"id": "Dualcast", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False},
                ],
                "monsters": [
                    {"id": "Cultist", "current_hp": 50, "block": 0, "intent": "BUFF", "move_adjusted_damage": -1, "move_hits": 0},
                ],
            },
            "actions": [
                {"action": "play_card", "index": 0, "label": "Zap"},
                {"action": "play_card", "index": 1, "label": "Dualcast"},
                {"action": "end_turn"},
            ],
        }
        choice, _ = combat_policy.choose_combat_action(defect_state)
        self.assertEqual(choice["action"], "play_card")
        self.assertEqual(choice["index"], 0)  # Zap first (not Dualcast with 0 orbs, not end_turn!)

        # Silent with Blade Dance must play Blade Dance instead of end_turn!
        silent_state = {
            **defect_state,
            "class": "THE_SILENT",
            "combat": {
                **defect_state["combat"],
                "hand": [{"id": "Blade Dance", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False}],
            },
            "actions": [
                {"action": "play_card", "index": 0, "label": "Blade Dance"},
                {"action": "end_turn"},
            ],
        }
        choice_s, _ = combat_policy.choose_combat_action(silent_state)
        self.assertEqual(choice_s["action"], "play_card")
        self.assertEqual(choice_s["index"], 0)

    def test_rl_policy_enforces_character_guard_and_supports_legacy_36dim_and_new_48dim(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed")
        model48 = OutOfCombatNet(d_model=32, emb_dim=16, n_heads=2)
        policy = RLPolicy(model48, meta={"character": "IRONCLAD"})
        silent_state = {
            "class": "THE_SILENT",
            "screen_type": "CARD_REWARD",
            "act": 1,
            "floor": 3,
            "current_hp": 60,
            "max_hp": 70,
            "gold": 99,
            "relics": [{"id": "Ring of the Snake"}],
            "potions": [],
            "screen_state": {"cards": [{"id": "Blade Dance", "cost": 1, "type": "SKILL"}, {"id": "Deadly Poison", "cost": 1, "type": "SKILL"}]},
            "decision": {"area": "deckbuilding", "context": {"deck": {"cards": [{"id": "Strike_G", "copies": 5}]}}},
        }
        options = [
            {"action": "choose", "index": 0, "token": "card:Blade Dance"},
            {"action": "choose", "index": 1, "token": "card:Deadly Poison"},
            {"action": "skip", "token": "skip"},
        ]
        enc = encode_decision(silent_state, options)
        self.assertEqual(len(enc["global"]), GLOBAL_DIM)
        # Ironclad RL policy must refuse to act on Silent!
        self.assertIsNone(policy.choose(silent_state, options))
        # Silent RL policy acts cleanly!
        silent_policy = RLPolicy(model48, meta={"character": "THE_SILENT"})
        self.assertIsNotNone(silent_policy.choose(silent_state, options))

        # Verify backward compatibility with 36-dim legacy checkpoints AND current rl_ironclad_a20.pt!
        legacy36 = OutOfCombatNet(d_model=64, emb_dim=16, global_dim=36)
        idx36, _, _ = legacy36.select_action(enc, deterministic=True)
        self.assertIn(idx36, {0, 1, 2})

        ironclad_ckpt = DEFAULT_POLICY_DIR / "rl_ironclad_a20.pt"
        if ironclad_ckpt.is_file():
            loaded_model, _ = OutOfCombatNet.load_checkpoint(ironclad_ckpt)
            self.assertIn(loaded_model.global_dim, {36, GLOBAL_DIM})
            idx, _, _ = loaded_model.select_action(enc, deterministic=True)
            self.assertIn(idx, {0, 1, 2})

    def test_combat_net_4char_features_and_legacy_compatibility(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed")
        from rl.combat_net import CombatNet, LEGACY_COMBAT_GLOBAL_DIM, LEGACY_HAND_ITEM_DIM, LEGACY_MONSTER_ITEM_DIM

        watcher_state = {
            "class": "WATCHER",
            "floor": 12,
            "act": 1,
            "room_type": "MonsterRoom",
            "potions": [],
            "combat": {
                "turn": 2,
                "player": {
                    "current_hp": 60, "max_hp": 72, "block": 4, "energy": 3, "stance": "Wrath",
                    "powers": [{"id": "Mantra", "amount": 5}, {"id": "MentalFortress", "amount": 4}],
                    "orbs": [{"id": "Frost"}, {"id": "Lightning"}],
                },
                "hand": [
                    {"id": "Tantrum", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True, "retains": False, "ethereal": False},
                    {"id": "Protect", "type": "SKILL", "cost": 2, "is_playable": True, "has_target": False, "retains": True, "ethereal": False},
                ],
                "monsters": [
                    {"id": "Lagavulin", "current_hp": 80, "max_hp": 110, "block": 0, "intent": "ATTACK", "move_adjusted_damage": 20, "move_hits": 1,
                     "powers": [{"id": "Poison", "amount": 6}, {"id": "BlockReturnPower", "amount": 2}]},
                ],
            },
        }
        flat = [
            {"action": "play_card", "index": 0, "target": 0, "token": "card:Tantrum"},
            {"action": "end_turn", "token": "end_turn"},
        ]
        enc = encode_combat_state(watcher_state, flat)
        self.assertEqual(len(enc["global"]), COMBAT_GLOBAL_DIM)
        self.assertEqual(len(enc["hand_feats"][0]), HAND_ITEM_DIM)
        self.assertEqual(len(enc["mon_feats"][0]), MONSTER_ITEM_DIM)

        # Verify legacy 36/12/14 CombatNet checkpoint still loads & runs cleanly on new 56/14/18 encodings!
        legacy = CombatNet(
            d_model=32, emb_dim=16,
            global_dim=LEGACY_COMBAT_GLOBAL_DIM,
            hand_dim=LEGACY_HAND_ITEM_DIM,
            mon_dim=LEGACY_MONSTER_ITEM_DIM,
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "legacy_combat.pt"
            legacy.save_checkpoint(p, meta={"character": "IRONCLAD"})
            loaded, _ = CombatNet.load_checkpoint(p)
            idx, _, _ = loaded.select_action(enc, deterministic=True)
            self.assertIn(idx, {0, 1})
