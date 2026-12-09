from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import MagicMock, patch

import agent
from combat_policy import choose_combat_action, should_escalate_to_solver
from engine_combat import EngineError


def _combat_state(
    *,
    char="IRONCLAD",
    floor=3,
    act=1,
    room_type="MonsterRoom",
    hp=70,
    max_hp=80,
    block=0,
    energy=3,
    stance="None",
    player_powers=(),
    hand=(),
    monsters=(),
    potions=(),
    relics=(),
    turn=1,
):
    actions = []
    live_targets = [
        i for i, m in enumerate(monsters)
        if not m.get("is_gone") and not m.get("half_dead") and m.get("current_hp", 1) > 0
    ]
    for idx, card in enumerate(hand):
        if card.get("is_playable", True):
            entry = {
                "action": "play_card",
                "index": idx,
                "label": card.get("name", card["id"]),
            }
            if card.get("has_target"):
                entry["target_indices"] = live_targets
            actions.append(entry)
    for idx, pot in enumerate(potions):
        if pot.get("can_use", True):
            entry = {"action": "use_potion", "index": idx, "label": pot.get("id", "Potion")}
            if pot.get("requires_target"):
                entry["target_indices"] = live_targets
            actions.append(entry)
    actions.append({"action": "end_turn"})
    return {
        "state_id": "s-1",
        "in_game": True,
        "ready_for_command": True,
        "class": char,
        "act": act,
        "floor": floor,
        "room_type": room_type,
        "room_phase": "COMBAT",
        "screen_type": "NONE",
        "current_hp": hp,
        "max_hp": max_hp,
        "relics": list(relics),
        "potions": list(potions),
        "combat": {
            "turn": turn,
            "player": {
                "current_hp": hp,
                "max_hp": max_hp,
                "block": block,
                "energy": energy,
                "stance": stance,
                "powers": list(player_powers),
                "orbs": [],
            },
            "hand": list(hand),
            "monsters": list(monsters),
        },
        "actions": actions,
    }


class CombatPolicyTest(TestCase):
    def test_takes_lethal_kill_over_block(self):
        state = _combat_state(
            hand=[
                {"id": "Defend_R", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False},
                {"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True},
            ],
            monsters=[
                {"id": "JawWorm", "current_hp": 5, "block": 0, "intent": "ATTACK", "move_adjusted_damage": 11, "move_hits": 1},
            ],
        )
        choice, source = choose_combat_action(state)
        self.assertEqual(choice["action"], "play_card")
        self.assertEqual(choice["index"], 1)
        self.assertEqual(choice["target"], 0)
        self.assertEqual(source, "combat_local")

    def test_watcher_avoids_wrath_when_high_incoming_without_exit(self):
        state = _combat_state(
            char="WATCHER",
            energy=2,
            hand=[
                {"id": "Eruption", "type": "ATTACK", "cost": 2, "is_playable": True, "has_target": True},
                {"id": "Defend_P", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False},
            ],
            monsters=[
                {"id": "GremlinNob", "current_hp": 80, "block": 0, "intent": "ATTACK", "move_adjusted_damage": 16, "move_hits": 1},
            ],
        )
        choice, _ = choose_combat_action(state)
        self.assertEqual(choice["action"], "play_card")
        self.assertEqual(choice["index"], 1)  # Defend_P instead of suicidal Eruption

    def test_defect_plays_core_surge_before_biased_cognition(self):
        state = _combat_state(
            char="DEFECT",
            energy=3,
            hand=[
                {"id": "Biased Cognition", "type": "POWER", "cost": 1, "is_playable": True, "has_target": False},
                {"id": "Core Surge", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True},
            ],
            monsters=[
                {"id": "Centurion", "current_hp": 70, "block": 0, "intent": "BUFF", "move_adjusted_damage": -1, "move_hits": 0},
            ],
        )
        choice, _ = choose_combat_action(state)
        self.assertEqual(choice["index"], 1)  # Core Surge first for Artifact

    def test_silent_applies_poison_before_catalyst(self):
        state = _combat_state(
            char="THE_SILENT",
            energy=2,
            hand=[
                {"id": "Catalyst", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": True},
                {"id": "Deadly Poison", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": True},
            ],
            monsters=[
                {"id": "Lagavulin", "current_hp": 100, "block": 0, "intent": "BUFF", "move_adjusted_damage": -1, "move_hits": 0, "powers": []},
            ],
        )
        choice, _ = choose_combat_action(state)
        self.assertEqual(choice["index"], 1)  # Deadly Poison before Catalyst

    def test_escalation_classifier_keeps_easy_hallway_local_and_escalates_boss_or_lethal(self):
        easy = _combat_state(
            floor=2,
            act=1,
            room_type="MonsterRoom",
            hp=75,
            max_hp=80,
            hand=[{"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True}],
            monsters=[{"id": "Cultist", "current_hp": 45, "block": 0, "intent": "BUFF", "move_adjusted_damage": -1, "move_hits": 0}],
        )
        self.assertEqual(should_escalate_to_solver(easy), (False, None))

        boss = _combat_state(
            floor=16,
            act=1,
            room_type="MonsterRoomBoss",
            hand=[{"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True}],
            monsters=[{"id": "SlimeBoss", "current_hp": 140, "block": 0, "intent": "ATTACK", "move_adjusted_damage": 35, "move_hits": 1}],
        )
        esc, reason = should_escalate_to_solver(boss)
        self.assertTrue(esc)
        self.assertEqual(reason, "boss_or_act4")

        lethal = _combat_state(
            floor=5,
            act=1,
            room_type="MonsterRoom",
            hp=12,
            max_hp=80,
            hand=[{"id": "Defend_R", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False}],
            monsters=[{"id": "JawWorm", "current_hp": 40, "block": 0, "intent": "ATTACK", "move_adjusted_damage": 15, "move_hits": 1}],
        )
        esc, reason = should_escalate_to_solver(lethal)
        self.assertTrue(esc)
        self.assertIn("lethal_incoming", reason)

    def test_sl_minimum_hp_loss_blocks_before_non_lethal_chip_strike(self):
        state = _combat_state(
            floor=3,
            act=1,
            hp=70,
            max_hp=80,
            energy=3,
            hand=[
                {"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True},
                {"id": "Defend_R", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False},
            ],
            monsters=[
                {"id": "JawWorm", "current_hp": 42, "block": 0, "intent": "ATTACK", "move_adjusted_damage": 11, "move_hits": 1},
            ],
        )
        choice, _ = choose_combat_action(state)
        self.assertEqual(choice["action"], "play_card")
        self.assertEqual(choice["index"], 1)  # Defend_R to minimize HP loss

    def test_sl_conserves_potions_when_hp_loss_is_low_and_uses_on_lethal_or_heart(self):
        # Healthy Act 1 Elite with GhostInAJar + CultistPotion and Defend covering incoming: must NOT burn potions!
        healthy_elite = _combat_state(
            floor=7,
            act=1,
            room_type="MonsterRoomElite",
            hp=72,
            max_hp=80,
            energy=3,
            hand=[
                {"id": "Defend_R", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False},
                {"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True},
            ],
            potions=[
                {"id": "CultistPotion", "can_use": True, "requires_target": False},
                {"id": "GhostInAJar", "can_use": True, "requires_target": False},
            ],
            monsters=[
                {"id": "Lagavulin", "current_hp": 110, "block": 0, "intent": "BUFF", "move_adjusted_damage": -1, "move_hits": 0},
            ],
        )
        choice, _ = choose_combat_action(healthy_elite)
        self.assertNotEqual(choice["action"], "use_potion")

        # Lethal unblockable incoming: MUST drink defensive potion to survive!
        lethal_state = _combat_state(
            floor=12,
            act=1,
            hp=10,
            max_hp=80,
            energy=1,
            hand=[{"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True}],
            potions=[{"id": "Block Potion", "can_use": True, "requires_target": False}],
            monsters=[
                {"id": "SlaverBlue", "current_hp": 45, "block": 0, "intent": "ATTACK", "move_adjusted_damage": 18, "move_hits": 1},
            ],
        )
        choice_l, _ = choose_combat_action(lethal_state)
        self.assertEqual(choice_l["action"], "use_potion")

        # Against The Heart: potions have zero residual value, drink freely!
        heart_state = _combat_state(
            floor=56,
            act=4,
            room_type="MonsterRoomBoss",
            hp=75,
            max_hp=80,
            energy=3,
            hand=[{"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True}],
            potions=[{"id": "CultistPotion", "can_use": True, "requires_target": False}],
            monsters=[
                {"id": "CorruptHeart", "current_hp": 800, "block": 0, "intent": "BUFF", "move_adjusted_damage": -1, "move_hits": 0},
            ],
        )
        choice_h, _ = choose_combat_action(heart_state)
        self.assertEqual(choice_h["action"], "use_potion")

    def test_sl_escalation_triggers_when_hand_cannot_prevent_heavy_hp_loss(self):
        # 16 incoming with zero block cards in hand -> escalate to solver to look for better line!
        unblockable = _combat_state(
            floor=5,
            act=1,
            hp=65,
            max_hp=80,
            energy=3,
            hand=[
                {"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True},
                {"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True},
            ],
            monsters=[
                {"id": "Looter", "current_hp": 45, "block": 0, "intent": "ATTACK", "move_adjusted_damage": 16, "move_hits": 1},
            ],
        )
        esc, reason = should_escalate_to_solver(unblockable)
        self.assertTrue(esc)
        self.assertIn("unblockable_hp_loss", reason)

        # Same 16 incoming, but 3 Defends in hand cover 15 (only 1 unblockable) -> stay fast & local!
        blockable = _combat_state(
            floor=5,
            act=1,
            hp=65,
            max_hp=80,
            energy=3,
            hand=[
                {"id": "Defend_R", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False},
                {"id": "Defend_R", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False},
                {"id": "Defend_R", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False},
            ],
            monsters=[
                {"id": "Looter", "current_hp": 45, "block": 0, "intent": "ATTACK", "move_adjusted_damage": 16, "move_hits": 1},
            ],
        )
        self.assertEqual(should_escalate_to_solver(blockable), (False, None))


class HybridAutoplayTest(TestCase):
    def test_hybrid_handles_easy_fight_locally_without_engine(self):
        easy_combat = _combat_state(
            floor=2,
            act=1,
            room_type="MonsterRoom",
            hp=75,
            max_hp=80,
            hand=[{"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True}],
            monsters=[{"id": "Cultist", "current_hp": 5, "block": 0, "intent": "BUFF", "move_adjusted_damage": -1, "move_hits": 0}],
        )
        reward = {
            "state_id": "s-2",
            "in_game": True,
            "ready_for_command": True,
            "class": "IRONCLAD",
            "act": 1,
            "floor": 2,
            "room_phase": "COMPLETE",
            "screen_type": "COMBAT_REWARD",
            "current_hp": 75,
            "max_hp": 80,
            "actions": [],
        }

        class FakeClient:
            def __init__(self):
                self.acts = []

            def get_state(self):
                return easy_combat

            def act(self, state_id, action, index=None, target=None):
                self.acts.append((state_id, action, index, target))
                return reward

        client = FakeClient()
        engine = MagicMock()
        result = agent.autoplay(
            client, {}, limit=5, stop_on_reward=True, combat_engine=engine, combat_backend="hybrid"
        )
        self.assertEqual(result["screen_type"], "COMBAT_REWARD")
        self.assertEqual(len(client.acts), 1)
        self.assertEqual(client.acts[0][1], "play_card")
        engine.run_fight.assert_not_called()

    def test_hybrid_falls_back_to_local_when_solver_unavailable_on_boss(self):
        boss_combat = _combat_state(
            floor=16,
            act=1,
            room_type="MonsterRoomBoss",
            hp=70,
            max_hp=80,
            hand=[{"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True}],
            monsters=[{"id": "SlimeBoss", "current_hp": 5, "block": 0, "intent": "BUFF", "move_adjusted_damage": -1, "move_hits": 0}],
        )
        reward = {
            "state_id": "s-2",
            "in_game": True,
            "ready_for_command": True,
            "class": "THE_SILENT",
            "act": 1,
            "floor": 16,
            "room_phase": "COMPLETE",
            "screen_type": "COMBAT_REWARD",
            "current_hp": 70,
            "max_hp": 80,
            "actions": [],
        }

        class FakeClient:
            def __init__(self):
                self.acts = []

            def get_state(self):
                return boss_combat

            def act(self, state_id, action, index=None, target=None):
                self.acts.append((state_id, action, index, target))
                return reward

        client = FakeClient()
        engine = MagicMock()
        engine.run_fight.side_effect = EngineError("Companion not listening on 8767")
        result = agent.autoplay(
            client, {}, limit=5, stop_on_reward=True, combat_engine=engine, combat_backend="hybrid"
        )
        self.assertEqual(result["screen_type"], "COMBAT_REWARD")
        self.assertEqual(engine.run_fight.call_count, 1)
        self.assertEqual(len(client.acts), 1)
        self.assertEqual(client.acts[0][1], "play_card")


class AutoLaunchAndRoutingTest(TestCase):
    def test_ensure_local_bridge_auto_launches_modthespire_and_waits(self):
        client = MagicMock()
        client.base = "http://127.0.0.1:8766"
        ready = {"in_game": False, "can_start": True}
        client.get_state.side_effect = [
            agent.ClientError("Bridge unavailable at http://127.0.0.1:8766. Check CommunicationMod and the port."),
            agent.ClientError("Bridge unavailable at http://127.0.0.1:8766. Check CommunicationMod and the port."),
            ready,
        ]
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        fake_paths = {
            "game_dir": Path("D:/fake/SlayTheSpire"),
            "java": Path("D:/fake/java.exe"),
            "modthespire": Path("D:/fake/ModTheSpire.jar"),
        }
        with patch.object(agent, "discover_modthespire_paths", return_value=fake_paths), \
             patch.object(agent, "discover_installed_mod_ids", return_value={"sts1-engine-solver", "sts1-agent-engine-companion"}), \
             patch.object(agent.subprocess, "Popen", return_value=fake_proc) as popen_mock, \
             patch.object(agent, "sleep"):
            state = agent.ensure_local_bridge(client, 8766, combat_backend="hybrid", auto_launch=True, launch_timeout=10.0)
        self.assertEqual(state, ready)
        popen_mock.assert_called_once()
        cmd = popen_mock.call_args.args[0]
        self.assertIn("--skip-launcher", cmd)
        self.assertIn("--mods", cmd)
        mods_arg = cmd[cmd.index("--mods") + 1]
        self.assertIn("basemod", mods_arg)
        self.assertIn("CommunicationMod", mods_arg)
        self.assertIn("sts1-engine-solver", mods_arg)

    def test_ensure_local_bridge_respects_no_launch(self):
        client = MagicMock()
        client.get_state.side_effect = agent.ClientError("Bridge unavailable at http://127.0.0.1:8766.")
        with patch.object(agent.subprocess, "Popen") as popen_mock:
            with self.assertRaisesRegex(agent.ClientError, "Bridge unavailable"):
                agent.ensure_local_bridge(client, 8766, auto_launch=False)
        popen_mock.assert_not_called()

    def test_play_command_routes_ironclad_local_flags_to_local_character(self):
        with patch.object(agent, "play_apotheosis", return_value=0) as apo_mock, \
             patch.object(agent, "play_local_character", return_value=0) as local_mock:
            agent.play_command([])
            apo_mock.assert_called_once_with([])
            local_mock.assert_not_called()

        with patch.object(agent, "play_apotheosis", return_value=0) as apo_mock, \
             patch.object(agent, "play_local_character", return_value=0) as local_mock:
            agent.play_command(["--character", "ironclad", "--combat-backend", "hybrid"])
            apo_mock.assert_not_called()
            local_mock.assert_called_once_with("IRONCLAD", ["--combat-backend", "hybrid"])


class CombatNetRoundtripTest(TestCase):
    def test_combat_net_save_and_load_scores_actions(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed")
        from rl.combat_net import CombatNet, CombatRLPolicy, load_combat_policy

        net = CombatNet(d_model=32, emb_dim=16)
        state = _combat_state(
            hand=[
                {"id": "Strike_R", "type": "ATTACK", "cost": 1, "is_playable": True, "has_target": True},
                {"id": "Defend_R", "type": "SKILL", "cost": 1, "is_playable": True, "has_target": False},
            ],
            monsters=[{"id": "Cultist", "current_hp": 40, "block": 0, "intent": "ATTACK", "move_adjusted_damage": 6, "move_hits": 1}],
        )
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "combat_test.pt"
            net.save_checkpoint(ckpt, meta={"character": "IRONCLAD"})
            loaded = load_combat_policy(ckpt)
            choice, source = choose_combat_action(state, combat_net=loaded)
            self.assertIn(choice["action"], {"play_card", "end_turn"})
            self.assertEqual(source, "combat_rl")
