from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from local_policy import DEFAULT_POLICY_DIR, candidates, choose_action, load_policies
from rl.encoder import encode_decision
from rl.macro_sim import IroncladMacroEnv
from rl.model import TORCH_AVAILABLE, OutOfCombatNet
from rl.policy import RLPolicy
from rl.ppo import bc_update, compute_gae, ppo_update
from rl.schema import CAND_DIM, DECK_ITEM_DIM, GLOBAL_DIM, VOCAB_SIZE, entity_id
from rl.train_rl import collect_bc_dataset


class RouteARLTest(TestCase):
    def test_entity_id_is_deterministic_and_in_bounds(self):
        self.assertEqual(entity_id(""), 0)
        id1 = entity_id("Corruption")
        id2 = entity_id("UnknownModCardXYZ")
        self.assertTrue(1 <= id1 < VOCAB_SIZE)
        self.assertTrue(1 <= id2 < VOCAB_SIZE)
        self.assertEqual(id2, entity_id("UnknownModCardXYZ"))

    def test_compute_gae_respects_episode_boundaries(self):
        rewards = [1.0, 2.0, 10.0]
        values = [0.5, 1.0, 2.0]
        dones = [False, True, True]
        adv, ret = compute_gae(rewards, values, dones, gamma=0.5, lam=1.0)
        # Step 1 (terminal): delta = 2.0 - 1.0 = 1.0 -> adv=1.0, ret=2.0
        # Step 0 (non-terminal): delta = 1.0 + 0.5*1.0 - 0.5 = 1.0; gae = 1.0 + 0.5*1.0 = 1.5 -> ret=2.0
        # Step 2 (new episode terminal): delta = 10.0 - 2.0 = 8.0 -> adv=8.0, ret=10.0
        self.assertAlmostEqual(adv[1], 1.0)
        self.assertAlmostEqual(adv[0], 1.5)
        self.assertAlmostEqual(adv[2], 8.0)
        self.assertAlmostEqual(ret[0], 2.0)
        self.assertAlmostEqual(ret[2], 10.0)

    def test_macro_sim_runs_full_a20_episodes_and_encodes_every_screen(self):
        models = load_policies(DEFAULT_POLICY_DIR, DEFAULT_POLICY_DIR / "heart-expanded.json")
        heart = models.get("a20_heart")
        screens_seen = set()
        for seed in range(1, 7):
            env = IroncladMacroEnv(seed=seed, ascension=20)
            state, done = env.reset()
            steps = 0
            while not done and steps < 400:
                options = candidates(state)
                self.assertTrue(options, f"No legal options on {state['screen_type']}")
                encoded = encode_decision(state, options, heart_model=heart)
                self.assertEqual(len(encoded["global"]), GLOBAL_DIM)
                self.assertEqual(len(encoded["deck_feats"][0]), DECK_ITEM_DIM)
                self.assertEqual(len(encoded["cand_feats"]), len(options))
                self.assertEqual(len(encoded["cand_feats"][0]), CAND_DIM)
                screens_seen.add(state["screen_type"])
                selected = choose_action(state, models)
                choice = selected[0] if selected is not None else options[0]
                state, _, done, _ = env.step(choice)
                steps += 1
            self.assertTrue(done)
        self.assertTrue({"EVENT", "MAP", "CARD_REWARD", "REST"} <= screens_seen)

    def test_rl_policy_hooks_into_choose_action_while_keeping_key_safety_rails(self):
        class StubModel:
            def __init__(self, pick_idx):
                self.pick_idx = pick_idx

            def select_action(self, encoded, deterministic=True, device="cpu"):
                return self.pick_idx, -0.1, 0.5

        rl_policy = RLPolicy(StubModel(pick_idx=1))
        card_state = {
            "class": "IRONCLAD", "ready_for_command": True, "act": 1, "floor": 3,
            "ascension_level": 20, "current_hp": 68, "max_hp": 75, "gold": 99,
            "relics": [{"id": "Burning Blood"}], "potions": [], "keys": {"emerald": False, "ruby": False, "sapphire": False},
            "screen_type": "CARD_REWARD",
            "screen_state": {"skip_available": True, "cards": [{"id": "Immolate", "cost": 2}, {"id": "Clash", "cost": 0}]},
            "actions": [{"action": "choose", "index": 0, "label": "Immolate"},
                        {"action": "choose", "index": 1, "label": "Clash"},
                        {"action": "skip"}],
            "decision": {"area": "deckbuilding", "context": {"deck": {"cards": [{"id": "Strike_R", "copies": 5}]}}},
        }
        choice, source = choose_action(card_state, {}, rl_policy=rl_policy)
        self.assertEqual(source, "rl")
        self.assertEqual(choice["index"], 1)

        # Mandatory A20 Ruby Key at Floor 49 must still override RL policy.
        rest_state = {
            **card_state, "act": 3, "floor": 49, "screen_type": "REST", "screen_state": {},
            "decision": {"area": "event", "context": {}},
            "actions": [{"action": "choose", "index": 0, "label": "rest"},
                        {"action": "choose", "index": 1, "label": "smith"},
                        {"action": "choose", "index": 2, "label": "recall"}],
        }
        choice2, source2 = choose_action(rest_state, {}, rl_policy=rl_policy)
        self.assertEqual(source2, "rules")
        self.assertEqual(choice2["token"], "choose:recall")

    def test_rl_policy_filters_shop_potions_when_potion_belt_is_full(self):
        class PickFirst:
            def select_action(self, encoded, deterministic=True, device="cpu"):
                return 0, -0.1, 0.0

        rl_policy = RLPolicy(PickFirst())
        shop_state = {
            "class": "IRONCLAD", "ready_for_command": True, "act": 2, "floor": 27,
            "ascension_level": 20, "current_hp": 60, "max_hp": 75, "gold": 200,
            "relics": [{"id": "Burning Blood"}],
            "potions": [{"id": "Fire Potion"}, {"id": "Block Potion"}],
            "screen_type": "SHOP_SCREEN",
            "screen_state": {
                "cards": [{"id": "Shrug It Off", "name": "耸肩无视", "price": 50, "cost": 1, "type": "SKILL"}],
                "relics": [],
                "potions": [{"id": "Energy Potion", "name": "能量药水", "price": 50}],
            },
            "actions": [
                {"action": "choose", "index": 0, "label": "能量药水"},
                {"action": "choose", "index": 1, "label": "耸肩无视"},
                {"action": "leave"},
            ],
            "decision": {"area": "deckbuilding", "context": {"deck": {"cards": [{"id": "Strike_R", "copies": 4}]}}},
        }
        choice, source = choose_action(shop_state, {}, rl_policy=rl_policy)
        self.assertEqual(source, "rl")
        self.assertEqual(choice["token"], "choose:耸肩无视")

    def test_collect_bc_dataset_builds_valid_pairs(self):
        data = collect_bc_dataset("macro", episodes=2, ascension=20, heart_model=DEFAULT_POLICY_DIR / "heart-expanded.json")
        self.assertGreater(len(data), 10)
        encoded, target = data[0]
        self.assertTrue(0 <= target < len(encoded["cand_ent_ids"]))

    @skipUnless(TORCH_AVAILABLE, "PyTorch not installed in this Python environment")
    def test_pytorch_model_bc_ppo_and_checkpoint_roundtrip(self):
        import torch
        data = collect_bc_dataset("macro", episodes=2, ascension=20, heart_model=None)
        model = OutOfCombatNet(d_model=64, emb_dim=16)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        bc_stats = bc_update(model, opt, data[:16], batch_size=8, epochs=1)
        self.assertGreaterEqual(bc_stats["bc_loss"], 0.0)

        transitions = []
        for enc, tgt in data[:8]:
            idx, lp, val = model.select_action(enc)
            transitions.append({"encoded": enc, "action": idx, "log_prob": lp, "value": val, "reward": 0.1, "done": False})
        transitions[-1]["done"] = True
        ppo_stats = ppo_update(model, opt, transitions, epochs=1, batch_size=4)
        self.assertIn("policy_loss", ppo_stats)

        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "test.pt"
            model.save_checkpoint(ckpt, meta={"test": True})
            loaded, meta = OutOfCombatNet.load_checkpoint(ckpt)
            self.assertEqual(meta["test"], True)
            idx, _, _ = loaded.select_action(data[0][0], deterministic=True)
            self.assertTrue(0 <= idx < len(data[0][0]["cand_ent_ids"]))
