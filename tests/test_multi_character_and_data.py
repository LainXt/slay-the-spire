import gzip
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import agent
import analyze_runs
from heart_policy import boss_relic_prior, choice_features
from local_policy import DEFAULT_POLICY_DIR, choose_action, event_score, load_policies
from run_strategy import boss_relic_score, card_value, grid_score, shop_score
import sync_heart_data
from train_heart import export_filtered_runs, filter_reason, reconstruct_state_at_floor, train
from train_policy import history_records


def _make_run(seed, character="IRONCLAD", *, ascension=20, victory=True, heart=True,
              picked_card="Shrug It Off", not_picked=("Wild Strike", "Clash"),
              boss_picked="Runic Pyramid", boss_not_picked=("Tiny House", "Busted Crown"),
              camp_key="SMITH", playtime=2400, timestamp=1600000000, chose_seed=False):
    fights = [{"floor": 16, "enemies": "Slime Boss", "damage": 10}]
    if heart:
        fights.append({"floor": 56, "enemies": "The Heart", "damage": 20})
    return {
        "seed_played": str(seed),
        "character_chosen": character,
        "ascension_level": ascension,
        "victory": victory,
        "is_daily": False,
        "is_trial": False,
        "is_endless": False,
        "is_prod": True,
        "chose_seed": chose_seed,
        "playtime": playtime,
        "timestamp": timestamp,
        "path_per_floor": ["M", "M", "M", "M", "M", "R"] + ["M"] * 50,
        "current_hp_per_floor": [75] * 56,
        "max_hp_per_floor": [80] * 56,
        "damage_taken": fights,
        "card_choices": [
            {"floor": 1, "picked": picked_card, "not_picked": list(not_picked)},
            {"floor": 2, "picked": "SKIP", "not_picked": ["Wild Strike", "Clash"]},
        ],
        "campfire_choices": [
            {"floor": 6, "key": camp_key},
        ],
        "boss_relics": [
            {"picked": boss_picked, "not_picked": list(boss_not_picked)},
        ],
        "relics_obtained": [],
        "event_choices": [],
    }


def _state(character, deck_cards, relics=(), *, act=2, floor=20, screen_type="CARD_REWARD",
           act_boss="The Champ", screen_state=None, keys=None):
    return {
        "ready_for_command": True,
        "in_game": True,
        "class": character,
        "act": act,
        "floor": floor,
        "ascension_level": 20,
        "current_hp": 60,
        "max_hp": 70,
        "gold": 200,
        "act_boss": act_boss,
        "screen_type": screen_type,
        "screen_state": screen_state or {},
        "relics": [{"id": r, "name": r} for r in relics],
        "potions": [{"id": "Potion Slot", "name": "Potion Slot"}],
        "keys": keys or {"emerald": True, "ruby": True, "sapphire": True},
        "decision": {
            "area": "deckbuilding" if screen_type == "CARD_REWARD" else "event",
            "context": {
                "deck": {
                    "cards": [
                        c if isinstance(c, dict) else {"id": c, "copies": 1, "cost": 1, "type": "SKILL"}
                        for c in deck_cards
                    ]
                }
            },
        },
    }


class MultiCharacterDataPipelineTest(unittest.TestCase):
    def test_history_records_streams_megacrit_gz_and_tar_gz(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run1 = _make_run("SEED-A", "THE_SILENT")
            run2 = _make_run("SEED-B", "DEFECT")
            # Mega Crit telemetry envelope inside .json.gz
            gz_path = root / "batch1.json.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
                json.dump([{"event": run1, "time_received": 1600000001}], handle)
            # Mega Crit JSONL inside .tar.gz with one bad line
            tar_path = root / "batch2.tar.gz"
            payload = (json.dumps({"event": run2}) + "\n{bad json\n").encode("utf-8")
            with tarfile.open(tar_path, "w:gz") as archive:
                info = tarfile.TarInfo(name="runs/chunk.jsonl")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))

            records = list(history_records(root))
            seeds = {(r["seed_played"], r["character_chosen"]) for r in records}
            self.assertEqual(seeds, {("SEED-A", "THE_SILENT"), ("SEED-B", "DEFECT")})

    def test_export_filtered_runs_enforces_strict_a20_heart_quality(self):
        raw_runs = [
            _make_run("OK-1", "IRONCLAD"),
            _make_run("OK-1", "IRONCLAD"),  # duplicate
            _make_run("OK-2", "THE_SILENT"),
            _make_run("LOW-ASC", "DEFECT", ascension=15),
            _make_run("NO-HEART", "WATCHER", heart=False),
            _make_run("SEEDED", "DEFECT", chose_seed=True),
            _make_run("FAST", "WATCHER", playtime=45),
            _make_run("OLD", "IRONCLAD", timestamp=1500000000),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "filtered.jsonl.gz"
            summary = export_filtered_runs(
                raw_runs, out, strict_quality=True, min_playtime=300, min_timestamp=1590000000,
            )
            self.assertEqual(summary["kept"], 2)
            self.assertEqual(summary["duplicates"], 1)
            self.assertEqual(summary["characters"], {"IRONCLAD": 1, "THE_SILENT": 1})
            self.assertEqual(summary["rejected"]["not_a20"], 1)
            self.assertEqual(summary["rejected"]["not_heart"], 1)
            self.assertEqual(summary["rejected"]["seeded"], 1)
            self.assertEqual(summary["rejected"]["playtime_too_short"], 1)
            self.assertEqual(summary["rejected"]["too_old"], 1)
            reloaded = list(history_records(out))
            self.assertEqual(len(reloaded), 2)

    def test_train_includes_boss_relics_and_priority_weighting(self):
        chars = ("IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER")
        base_runs = [
            _make_run(f"BASE-{i}", chars[i % 4], boss_picked="Runic Pyramid", boss_not_picked=("Tiny House", "Busted Crown"))
            for i in range(12)
        ]
        priority_runs = [
            _make_run(f"PRO-{i}", chars[i % 4], boss_picked="Coffee Dripper", boss_not_picked=("Tiny House", "Busted Crown"))
            for i in range(8)
        ]
        model = train(base_runs, priority_runs=priority_runs, priority_weight=3.0)
        self.assertEqual(model["episodes"], 20)
        self.assertIn("boss_relics", model)
        self.assertIn("boss_relics", model["evaluation"])
        self.assertEqual(set(model["characters"]), set(chars))

        # Verify boss_relic_prior integrates cleanly into choose_action on BOSS_REWARD.
        state = _state(
            "DEFECT",
            ["Strike_B", "Defend_B", "Zap", "Dualcast"],
            screen_type="BOSS_REWARD",
            floor=17,
            screen_state={
                "relics": [
                    {"id": "Tiny House", "name": "Tiny House"},
                    {"id": "Coffee Dripper", "name": "Coffee Dripper"},
                ]
            },
        )
        state["actions"] = [
            {"action": "choose", "index": 0, "label": "Tiny House"},
            {"action": "choose", "index": 1, "label": "Coffee Dripper"},
            {"action": "skip", "label": "Skip"},
        ]
        priors = boss_relic_prior(
            state,
            [
                {"action": "choose", "index": 0, "token": "choose:tiny house"},
                {"action": "choose", "index": 1, "token": "choose:coffee dripper"},
            ],
            model,
        )
        self.assertGreater(priors["choose:coffee dripper"], priors["choose:tiny house"])
        action, source = choose_action(state, {"a20_heart": model})
        self.assertEqual(source, "rules")
        self.assertEqual(action["index"], 1)

    def test_silent_defect_and_watcher_strategy_synergies(self):
        # Silent: Catalyst requires poison; Alchemize penalized under Sozu; HoveringKite boosted by discard.
        silent_no_poison = _state("THE_SILENT", ["Strike_G", "Defend_G", "Neutralize", "Survivor"])
        silent_poison = _state("THE_SILENT", ["Strike_G", "Defend_G", "Deadly Poison", "Noxious Fumes"])
        self.assertLess(card_value(silent_no_poison, {"id": "Catalyst", "cost": 1, "type": "SKILL"}), 0)
        self.assertGreater(card_value(silent_poison, {"id": "Catalyst", "cost": 1, "type": "SKILL"}), 1.0)

        silent_sozu = _state("THE_SILENT", ["Strike_G", "Defend_G", "Acrobatics", "Calculated Gamble"], relics=("Sozu",))
        silent_clean = _state("THE_SILENT", ["Strike_G", "Defend_G", "Acrobatics", "Calculated Gamble"])
        self.assertLess(
            card_value(silent_sozu, {"id": "Alchemize", "cost": 1, "type": "SKILL"}),
            card_value(silent_clean, {"id": "Alchemize", "cost": 1, "type": "SKILL"}) - 1.5,
        )
        kite_state = _state(
            "THE_SILENT",
            ["Acrobatics", "Calculated Gamble", "Prepared"],
            screen_type="BOSS_REWARD",
            screen_state={"relics": [{"id": "HoveringKite", "name": "Hovering Kite"}]},
        )
        self.assertGreater(boss_relic_score(kite_state, {"action": "choose", "index": 0}), 3.0)

        # Defect: Biased Cognition boosted by Core Surge / Orange Pellets; Hyperbeam penalized in frost+focus deck.
        defect_orb = _state(
            "DEFECT",
            ["Defragment", "Glacier", "Coolheaded", "Cold Snap", "Core Surge"],
            relics=("Orange Pellets",),
            act=2,
        )
        self.assertGreater(card_value(defect_orb, {"id": "Biased Cognition", "cost": 1, "type": "POWER"}), 4.0)
        self.assertLess(card_value(defect_orb, {"id": "Hyperbeam", "cost": 2, "type": "ATTACK"}), 0.5)

        # Watcher: Eruption top Act 1 upgrade; MentalFortress boosted by stances; Velvet Choker avoided.
        watcher = _state(
            "WATCHER",
            ["Eruption", "Vigilance", "Tantrum", "FearNoEvil"],
            act=1,
            floor=6,
            screen_type="GRID",
            screen_state={
                "for_upgrade": True,
                "cards": [
                    {"id": "Strike_P", "rarity": "BASIC", "upgrades": 0},
                    {"id": "Eruption", "rarity": "BASIC", "upgrades": 0},
                ],
            },
        )
        self.assertGreater(
            grid_score(watcher, {"action": "choose", "index": 1}),
            grid_score(watcher, {"action": "choose", "index": 0}) + 5.0,
        )
        self.assertGreater(card_value(watcher, {"id": "MentalFortress", "cost": 1, "type": "POWER"}), 2.0)
        choker_state = _state(
            "WATCHER",
            ["Eruption", "Vigilance", "Tantrum", "InnerPeace"],
            screen_type="BOSS_REWARD",
            screen_state={"relics": [{"id": "Velvet Choker", "name": "Velvet Choker"}, {"id": "VioletLotus", "name": "Violet Lotus"}]},
        )
        self.assertGreater(
            boss_relic_score(choker_state, {"action": "choose", "index": 1}),
            boss_relic_score(choker_state, {"action": "choose", "index": 0}) + 2.0,
        )

    def test_play_command_routes_four_characters(self):
        with patch.object(agent, "play_apotheosis", return_value=0) as apoth:
            self.assertEqual(agent.play_command(["--character", "ironclad", "--advise"]), 0)
            apoth.assert_called_once_with(["--advise"])

        with patch.object(agent, "play_apotheosis", return_value=0) as apoth:
            self.assertEqual(agent.play_command(["-c", "铁甲", "--act1"]), 0)
            apoth.assert_called_once_with(["--act1"])

        with patch.object(agent, "play_local_character", return_value=0) as local:
            self.assertEqual(agent.play_command(["--character=silent", "--seed", "ABC"]), 0)
            local.assert_called_once_with("THE_SILENT", ["--seed", "ABC"])

        with patch.object(agent, "play_local_character", return_value=0) as local:
            self.assertEqual(agent.play_command(["--character", "机器人"]), 0)
            local.assert_called_once_with("DEFECT", [])

        with patch.object(agent, "play_local_character", return_value=0) as local:
            self.assertEqual(agent.play_command(["--character", "watcher"]), 0)
            local.assert_called_once_with("WATCHER", [])

    def test_play_local_character_auto_starts_from_main_menu(self):
        fake_client = MagicMock()
        fake_client.get_state.return_value = {"in_game": False, "can_start": True}
        with patch.object(agent, "Client", return_value=fake_client), \
             patch.object(agent, "EngineCombat"), \
             patch.object(agent, "load_policies", return_value={}), \
             patch.object(agent, "load_expert", return_value=((), "nosl")), \
             patch.object(agent, "autoplay", return_value={"steps": 12, "floor": 56, "victory": True}) as auto:
            code = agent.play_local_character("DEFECT", ["--ascension", "20", "--seed", "TEST123"])
        self.assertEqual(code, 0)
        fake_client.start.assert_called_once_with("DEFECT", ascension=20, seed="TEST123")
        auto.assert_called_once()

    def test_sync_heart_data_combines_megacrit_and_priority_and_updates_model(self):
        chars = ("IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            megacrit_dir = root / "sources" / "megacrit"
            priority_dir = root / "sources" / "priority"
            megacrit_dir.mkdir(parents=True)
            priority_dir.mkdir(parents=True)

            dump_runs = [
                {"event": _make_run(f"MC-{i}", chars[i % 4], boss_picked="Runic Pyramid")}
                for i in range(12)
            ]
            # Include one invalid run that strict_quality should filter out.
            dump_runs.append({"event": _make_run("MC-BAD", "DEFECT", playtime=30)})
            with gzip.open(megacrit_dir / "2020-09.json.gz", "wt", encoding="utf-8") as handle:
                json.dump(dump_runs, handle)

            pro_lines = [
                json.dumps(_make_run(f"PRO-{i}", chars[i % 4], boss_picked="Coffee Dripper"))
                for i in range(8)
            ]
            (priority_dir / "streamer.jsonl").write_text("\n".join(pro_lines) + "\n", encoding="utf-8")

            clean_out = root / "a20h-clean.jsonl.gz"
            model_out = root / "heart-expanded.json"
            # Seed an initial reference model to verify before-vs-after reference scoring.
            prev_model = train([_make_run(f"REF-{i}", chars[i % 4]) for i in range(8)])
            model_out.write_text(json.dumps(prev_model), encoding="utf-8")

            report = sync_heart_data.run_sync(
                sources_dir=root / "sources",
                fetch_public=False,
                strict_quality=True,
                clean_out=clean_out,
                model_out=model_out,
            )
            self.assertEqual(report["episodes"], 20)
            self.assertEqual(report["export"]["kept"], 20)
            self.assertEqual(report["export"]["rejected"]["playtime_too_short"], 1)
            self.assertEqual(len(report["base_sources"]), 1)
            self.assertEqual(len(report["priority_sources"]), 1)
            self.assertIn("boss_relics", report["evaluation"])
            self.assertIn("reference_correct", report["evaluation"]["cards"])
            self.assertTrue(clean_out.is_file())
            saved = json.loads(model_out.read_text(encoding="utf-8"))
            self.assertIn("boss_relics", saved)
            self.assertIn("by_character", saved["evaluation"]["cards"])
            # Critical regression check: load_policies must accept v2 heart models written by train_heart/sync_heart_data.
            loaded = load_policies(DEFAULT_POLICY_DIR, model_out)
            self.assertEqual(loaded["a20_heart"]["version"], 3)
            self.assertIn("boss_relics", loaded["a20_heart"])

    def test_load_policies_rejects_invalid_version_or_bad_boss_relics(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_v = Path(tmp) / "bad_version.json"
            bad_v.write_text(json.dumps({"version": 99, "cards": {}, "camp": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policies(DEFAULT_POLICY_DIR, bad_v)

            bad_br = Path(tmp) / "bad_br.json"
            bad_br.write_text(json.dumps({"version": 2, "cards": {}, "camp": {}, "boss_relics": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policies(DEFAULT_POLICY_DIR, bad_br)

    def test_reconstruct_state_tracks_shop_purchases_and_event_transforms(self):
        run = _make_run("SHOP-1", "DEFECT")
        run["relics"] = ["Cracked Core", "Orange Pellets"]
        run["items_purchased"] = ["Orange Pellets", "Core Surge", "Fire Potion"]
        run["item_purchase_floors"] = [4, 4, 4]
        run["event_choices"] = [
            {"floor": 5, "cards_transformed": ["Strike_B"], "cards_obtained": ["Biased Cognition"]},
        ]
        ctx = reconstruct_state_at_floor(run, 10)
        self.assertIn("OrangePellets", ctx["relics"])
        self.assertIn("Cracked Core", ctx["relics"])
        self.assertEqual(ctx["deck"]["Core Surge"], 1)
        self.assertEqual(ctx["deck"]["Biased Cognition"], 1)
        self.assertEqual(ctx["deck"]["Strike_B"], 3)
        self.assertNotIn("Fire Potion", ctx["deck"])

    def test_camp_features_and_watcher_shop_event_heuristics(self):
        camp_feats = choice_features("camp", "rest", "THE_SILENT", 10, 0.5)
        self.assertEqual(camp_feats["rest/THE_SILENT"], 1)

        # Watcher with MentalFortress prefers removing Defend_P over Strike_P and values shop purge highly.
        watcher_purge = _state(
            "WATCHER",
            ["Strike_P", "Defend_P", "Eruption", "Vigilance", "MentalFortress"],
            screen_type="GRID",
            screen_state={
                "for_purge": True,
                "cards": [
                    {"id": "Strike_P", "rarity": "BASIC", "upgrades": 0},
                    {"id": "Defend_P", "rarity": "BASIC", "upgrades": 0},
                ],
            },
        )
        self.assertGreater(
            grid_score(watcher_purge, {"action": "choose", "index": 1}),
            grid_score(watcher_purge, {"action": "choose", "index": 0}),
        )
        watcher_shop = _state(
            "WATCHER",
            ["Strike_P", "Defend_P", "Eruption", "Vigilance"],
            screen_type="SHOP_SCREEN",
            screen_state={"purge_available": True, "purge_cost": 75, "cards": [], "relics": [], "potions": []},
        )
        self.assertGreater(shop_score(watcher_shop, {"action": "choose", "token": "choose:purge"}), 1.5)

        # Events: Council of Ghosts + Well Laid Plans, Vampires + Blood Vial, Colosseum victory vs cowardice.
        silent_ghosts = _state(
            "THE_SILENT",
            ["Well Laid Plans", "Acrobatics"],
            screen_type="EVENT",
            screen_state={"event_id": "Ghosts", "options": []},
        )
        silent_ghosts["actions"] = [
            {"action": "choose", "index": 0, "label": "Accept"},
            {"action": "choose", "index": 1, "label": "Refuse"},
        ]
        self.assertGreater(
            event_score(silent_ghosts, {"action": "choose", "index": 0, "token": "ghosts:accept"}),
            event_score(silent_ghosts, {"action": "choose", "index": 1, "token": "ghosts:refuse"}) + 2.0,
        )

        vamp = _state(
            "IRONCLAD",
            ["Strike_R", "Strike_R", "Strike_R", "Strike_R"],
            relics=("Blood Vial",),
            screen_type="EVENT",
            screen_state={"event_id": "Vampires", "options": []},
        )
        vamp["actions"] = [
            {"action": "choose", "index": 0, "label": "Offer Blood Vial"},
            {"action": "choose", "index": 1, "label": "Refuse"},
        ]
        self.assertGreater(
            event_score(vamp, {"action": "choose", "index": 0, "token": "vampires:offer blood vial"}),
            event_score(vamp, {"action": "choose", "index": 1, "token": "vampires:refuse"}),
        )

    def test_analyze_runs_aggregates_runs_traces_and_apotheosis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Steam-style .run files
            runs_dir = root / "runs"
            runs_dir.mkdir()
            win_run = _make_run("S1", "THE_SILENT")
            win_run["floor_reached"] = 56
            loss_run = _make_run("S2", "DEFECT", victory=False, heart=False)
            loss_run["floor_reached"] = 25
            loss_run["killed_by"] = "Book of Stabbing"
            (runs_dir / "1.run").write_text(json.dumps(win_run), encoding="utf-8")
            (runs_dir / "2.run").write_text(json.dumps(loss_run), encoding="utf-8")

            # 2) Autoplay JSONL trace
            trace = root / "trace.jsonl"
            trace.write_text(
                "\n".join([
                    json.dumps({"kind": "fight", "episode": "W1:WATCHER", "state": {"class": "WATCHER", "ascension_level": 20, "seed": "W1", "floor": 16, "combat": {"monsters": [{"id": "Hexaghost"}]}}}),
                    json.dumps({"kind": "stop", "episode": "W1:WATCHER", "state": {"class": "WATCHER", "ascension_level": 20, "seed": "W1", "floor": 16}, "result": {"floor": 16, "victory": False}}),
                ]) + "\n",
                encoding="utf-8",
            )

            # 3) Apotheosis bridge JSON
            apoth_dir = root / "apoth"
            apoth_dir.mkdir()
            (apoth_dir / "run1.json").write_text(
                json.dumps({"character": "IRONCLAD", "ascension": 20, "seed": "A1", "floor": 56, "victory": True, "heart_victory": True}),
                encoding="utf-8",
            )

            records = (
                analyze_runs.load_run_history_records(runs_dir)
                + analyze_runs.load_trace_records(trace)
                + analyze_runs.load_apotheosis_records(apoth_dir)
            )
            summary = analyze_runs.summarize_records(records, ascension=20)
            self.assertEqual(summary["overall"]["runs"], 4)
            self.assertEqual(summary["overall"]["wins"], 2)
            self.assertEqual(summary["overall"]["heart_wins"], 2)
            self.assertEqual(set(summary["by_character"]), {"IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER"})
            killers = {k["enemy"] for k in summary["overall"]["top_killers"]}
            self.assertEqual(killers, {"Book of Stabbing", "Hexaghost"})
            report_text = analyze_runs.format_report(summary)
            self.assertIn("Per-character breakdown:", report_text)
            self.assertIn("THE_SILENT", report_text)

    def test_sync_heart_data_download_archive_caches_and_reuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "archive.zip"

            class _FakeResponse:
                def __init__(self, data):
                    self._buf = io.BytesIO(data)
                def read(self, n=-1):
                    return self._buf.read(n)
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    return False

            with patch.object(sync_heart_data, "urlopen", return_value=_FakeResponse(b"PK\x05\x06" + b"\x00" * 18)) as mocked:
                path1, fetched1 = sync_heart_data.download_archive("https://example.invalid/data.zip", dest)
                path2, fetched2 = sync_heart_data.download_archive("https://example.invalid/data.zip", dest)
            self.assertEqual(path1, dest)
            self.assertEqual(path2, dest)
            self.assertTrue(fetched1)
            self.assertFalse(fetched2)
            mocked.assert_called_once()


if __name__ == "__main__":
    unittest.main()
