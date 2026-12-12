from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from local_policy import DEFAULT_POLICY_DIR, candidates, choose_action, event_score, load_policies
from rl.encoder import encode_decision
from rl.lightspeed_env import LightspeedIroncladEnv
from rl.macro_sim import IroncladMacroEnv
from rl.model import TORCH_AVAILABLE, OutOfCombatNet
from rl.policy import RLPolicy
from rl.ppo import bc_update, compute_gae, ppo_update
from rl.schema import CAND_DIM, DECK_ITEM_DIM, GLOBAL_DIM, VOCAB_SIZE, canonical_event_token, entity_id
from rl.train_rl import collect_bc_dataset, evaluate_policy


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

    def test_rl_policy_never_picks_return_or_cancel_on_map_or_grid(self):
        class PickLast:
            def select_action(self, encoded, deterministic=True, device="cpu"):
                return len(encoded["cand_ent_ids"]) - 1, -0.1, 0.0

        rl_policy = RLPolicy(PickLast())
        map_state = {
            "class": "IRONCLAD", "ready_for_command": True, "act": 2, "floor": 31,
            "ascension_level": 20, "current_hp": 50, "max_hp": 75, "gold": 100,
            "relics": [], "potions": [], "keys": {},
            "screen_type": "MAP", "screen_state": {},
            "actions": [
                {"action": "choose", "index": 0, "label": "x=1"},
                {"action": "choose", "index": 1, "label": "x=3"},
                {"action": "return"},
            ],
            "decision": {"area": "route", "context": {
                "deck": {"cards": [{"id": "Strike_R", "copies": 4}]},
                "branches": [
                    {"index": 0, "node": {"symbol": "M"}, "paths": ["MR"]},
                    {"index": 1, "node": {"symbol": "R"}, "paths": ["RM"]},
                ],
            }},
        }
        choice, source = choose_action(map_state, {}, rl_policy=rl_policy)
        self.assertEqual(source, "rl")
        self.assertEqual(choice["action"], "choose")
        self.assertEqual(choice["index"], 1)

    def test_cross_language_event_and_neow_encoding_match(self):
        self.assertEqual(
            entity_id(canonical_event_token("The Library", "read")),
            entity_id(canonical_event_token("The Library", "阅读")),
        )
        self.assertEqual(
            entity_id(canonical_event_token("The Library", "sleep")),
            entity_id(canonical_event_token("The Library", "睡觉")),
        )
        self.assertEqual(
            entity_id(canonical_event_token("Neow Event", "Obtain a random common relic.")),
            entity_id(canonical_event_token("Neow Event", "获得一件随机普通遗物")),
        )
        self.assertEqual(
            entity_id(canonical_event_token("Neow Event", "Lose all gold. Obtain a random rare relic.")),
            entity_id(canonical_event_token("Neow Event", "失去所有金币。获得一件随机稀有遗物")),
        )

        # Verify event_score differentiates sts_lightspeed's exact Neow strings.
        neow_state = {
            "class": "IRONCLAD", "screen_type": "EVENT", "current_hp": 68, "max_hp": 75,
            "relics": [{"id": "Burning Blood"}], "potions": [{"id": "Potion Slot"}, {"id": "Potion Slot"}],
            "screen_state": {"event_id": "Neow Event", "options": []}, "actions": [],
        }
        s_relic = event_score(neow_state, {"action": "choose", "index": 0, "token": "neow event:obtain a random common relic."})
        s_hp = event_score(neow_state, {"action": "choose", "index": 1, "token": "neow event:max hp +10%."})
        s_swap = event_score(neow_state, {"action": "choose", "index": 3, "token": "neow event:lose your starter relic. obtain a random boss relic."})
        self.assertGreater(s_relic, s_hp)
        self.assertGreater(s_hp, s_swap)

    def test_lightspeed_chest_action_zero_opens_and_one_leaves(self):
        env = object.__new__(LightspeedIroncladEnv)
        env.ascension = 20
        executed = []

        class FakeGC:
            def rl_execute_action(self, bits):
                executed.append(bits)

        env.gc = FakeGC()
        snap = {
            "screen_state": 6,
            "relics": [{"id": "Burning Blood"}],
            "actions": [{"bits": 100, "idx1": 0, "idx2": 0, "rtype": 0},
                        {"bits": 101, "idx1": 1, "idx2": 0, "rtype": 0}],
        }
        self.assertTrue(env._auto_step_trivial(snap))
        self.assertEqual(executed, [100])

    def test_evaluate_policy_rules_mode_uses_choose_action(self):
        models = load_policies(DEFAULT_POLICY_DIR, DEFAULT_POLICY_DIR / "heart-expanded.json")
        res = evaluate_policy(None, "macro", [1, 2], 20, models, use_rl=False)
        self.assertEqual(res["mode"], "rules")
        self.assertEqual(res["seeds"], 2)
        self.assertGreater(res["mean_floor"], 0)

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

    def test_rl_policy_guardrails_smith_boss_trap_and_act4_potion(self):
        from rl.policy import apply_policy_guardrails

        # 1) Healthy campfire filters out wasteful rest and forces smith when only rest+smith exist.
        rest_state = {
            "screen_type": "REST",
            "floor": 10,
            "current_hp": 60,
            "max_hp": 80,
            "relics": [],
        }
        rest_opts = [
            {"action": "choose", "index": 0, "token": "choose:rest"},
            {"action": "choose", "index": 1, "token": "choose:smith"},
        ]
        forced, _ = apply_policy_guardrails(rest_state, rest_opts)
        self.assertEqual(forced["token"], "choose:smith")

        # 2) Boss relic trap filters out Snecko+Pyramid and Act 1 Busted Crown.
        boss_state = {
            "screen_type": "BOSS_REWARD",
            "act": 1,
            "relics": [{"id": "Snecko Eye"}],
            "screen_state": {
                "relics": [
                    {"id": "Runic Pyramid", "name": "Runic Pyramid"},
                    {"id": "Busted Crown", "name": "Busted Crown"},
                    {"id": "Cursed Key", "name": "Cursed Key"},
                ]
            },
            "decision": {"context": {"deck": {"cards": []}}},
        }
        boss_opts = [
            {"action": "choose", "index": 0, "token": "choose:runic pyramid"},
            {"action": "choose", "index": 1, "token": "choose:busted crown"},
            {"action": "choose", "index": 2, "token": "choose:cursed key"},
        ]
        forced_boss, _ = apply_policy_guardrails(boss_state, boss_opts)
        self.assertEqual(forced_boss["index"], 2)

        # 3) Act 4 shop buys high-value Heart potion when a slot is open and gold suffices.
        a4_shop = {
            "screen_type": "SHOP_SCREEN",
            "act": 4,
            "floor": 54,
            "gold": 120,
            "relics": [],
            "potions": [{"id": "Potion Slot", "name": "Potion Slot"}],
            "screen_state": {
                "potions": [{"id": "FairyPotion", "name": "Fairy in a Bottle", "price": 100}],
            },
        }
        shop_opts = [
            {"action": "choose", "index": 0, "token": "choose:fairy in a bottle"},
            {"action": "leave", "token": "leave"},
        ]
        forced_pot, _ = apply_policy_guardrails(a4_shop, shop_opts)
        self.assertEqual(forced_pot["index"], 0)

    def test_alphazero_combat_nn_loads_and_macro_autopsy_guards_hold(self):
        from rl.lightspeed_env import LIGHTSPEED_AVAILABLE
        from run_strategy import boss_relic_score, shop_score

        if LIGHTSPEED_AVAILABLE:
            import slaythespire as sts
            status = sts.combat_nn_status()
            self.assertTrue(status.get("has_combat_net"))
            self.assertTrue(status.get("has_run_net"))

        # Secret Portal always prefers Leave over teleporting early to Act 3 Boss.
        portal_state = {
            "class": "IRONCLAD", "screen_type": "EVENT", "current_hp": 70, "max_hp": 80,
            "relics": [], "potions": [], "screen_state": {"event_id": "Secret Portal", "options": []},
            "actions": [{"action": "choose", "index": 0, "label": "Enter the Portal"},
                        {"action": "choose", "index": 1, "label": "Leave"}],
        }
        self.assertGreater(
            event_score(portal_state, {"action": "choose", "index": 1, "token": "secret portal:leave"}),
            event_score(portal_state, {"action": "choose", "index": 0, "token": "secret portal:enter the portal"}),
        )

        # Act 4 shop does not penalize spending leftover gold on good relics.
        a4_shop = {
            "class": "IRONCLAD", "screen_type": "SHOP_SCREEN", "act": 4, "floor": 54, "gold": 260,
            "current_hp": 70, "max_hp": 80, "relics": [], "potions": [],
            "decision": {"context": {"deck": {"cards": []}}},
            "screen_state": {"relics": [{"id": "Torii", "name": "Torii", "price": 250}]},
        }
        self.assertGreater(shop_score(a4_shop, {"action": "choose", "index": 0, "token": "choose:torii"}), 3.0)

        # 3-energy Act 2 Ironclad prefers Coffee Dripper over Calling Bell / Empty Cage.
        br_state = {
            "class": "IRONCLAD", "screen_type": "BOSS_REWARD", "act": 2,
            "relics": [{"id": "Burning Blood"}], "decision": {"context": {"deck": {"cards": []}}},
            "screen_state": {"relics": [{"id": "Coffee Dripper"}, {"id": "Calling Bell"}, {"id": "Empty Cage"}]},
        }
        self.assertGreater(
            boss_relic_score(br_state, {"action": "choose", "index": 0}),
            boss_relic_score(br_state, {"action": "choose", "index": 1}),
        )
        self.assertGreater(
            boss_relic_score(br_state, {"action": "choose", "index": 0}),
            boss_relic_score(br_state, {"action": "choose", "index": 2}),
        )

    @skipUnless(TORCH_AVAILABLE, "PyTorch not installed in this Python environment")
    def test_gpu_combat_net_and_spv2_binary_roundtrip(self):
        import numpy as np
        import torch
        from rl.gpu_combat_net import FLOAT_ROW_DIM, INT_ROW_DIM, OUT_ROW_DIM, GpuCombatNet, GpuInferenceService
        from rl.train_combat_puct_v2 import CombatPuctNetV2
        from rl.lightspeed_env import LIGHTSPEED_AVAILABLE

        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "gpu_test.pt"
            net = GpuCombatNet()
            net.save_checkpoint(ckpt, meta={"character": "IRONCLAD"})
            svc = GpuInferenceService(ckpt, device="cpu", use_fp16=False, max_batch=16)
            ints = np.zeros((4, INT_ROW_DIM), dtype=np.int32)
            ints[:, 0] = 5
            ints[:, 74] = 3
            ints[:, 79] = 5
            ints[:, 103] = 3
            floats = np.zeros((4, FLOAT_ROW_DIM), dtype=np.float32)
            out = svc.eval_packed(ints, floats)
            self.assertEqual(out.shape, (4, OUT_ROW_DIM))
            self.assertAlmostEqual(float(out[0, :3].sum()), 1.0, places=4)

            v2 = CombatPuctNetV2()
            logits, vf, vr = v2.forward_packed(torch.from_numpy(ints), torch.from_numpy(floats))
            self.assertEqual(tuple(logits.shape), (4, 24))
            self.assertEqual(tuple(vf.shape), (4,))
            self.assertEqual(tuple(vr.shape), (4,))
            spv2_path = Path(tmp) / "spv2.bin"
            nbytes = v2.export_binary(spv2_path)
            self.assertGreater(nbytes, 300_000)
            if LIGHTSPEED_AVAILABLE:
                import slaythespire as sts
                self.assertTrue(sts.load_combat_nn_bytes(spv2_path.read_bytes()))
                self.assertTrue(sts.combat_nn_status().get("has_combat_net"))
                # Restore production SPV2 weights after synthetic round-trip
                prod_v2 = DEFAULT_POLICY_DIR / "combat_puct_nn_v2.bin"
                if prod_v2.is_file():
                    self.assertTrue(sts.load_combat_nn_bytes(prod_v2.read_bytes()))
