"""Adapter wrapping gamerpuppy/sts_lightspeed (`slaythespire` pybind11 module) for Route A RL.

Inside combat, `sts_lightspeed`'s built-in C++ MCTS agent (`Agent.play_battle`) plays the fight.
Outside combat, `gc.rl_snapshot()` and `gc.rl_execute_action(bits)` expose the exact canonical
`state` dict consumed by `rl.encoder` and `local_policy`, with zero ID mismatch against live STS1.
"""

import os

from decision import decision_context

if os.name == "nt" and os.path.isdir(r"C:\msys64\ucrt64\bin"):
    os.add_dll_directory(r"C:\msys64\ucrt64\bin")

try:
    import slaythespire as sts
    LIGHTSPEED_AVAILABLE = True
    _POLICY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "policies")
    _nn_mode = os.environ.get("STS_NN_MODE", "v2").lower()
    _nn_files = ("combat_puct_nn.bin", "combat_puct_nn_v2.bin") if _nn_mode == "v2" else ("combat_puct_nn.bin",)
    for _nn_name in _nn_files:
        _COMBAT_NN_BIN = os.path.join(_POLICY_DIR, _nn_name)
        if os.path.isfile(_COMBAT_NN_BIN):
            if hasattr(sts, "load_combat_nn_bytes"):
                with open(_COMBAT_NN_BIN, "rb") as _nn_f:
                    sts.load_combat_nn_bytes(_nn_f.read())
            elif hasattr(sts, "load_combat_nn"):
                try:
                    _rel_nn = os.path.relpath(_COMBAT_NN_BIN)
                except ValueError:
                    _rel_nn = _COMBAT_NN_BIN
                if not sts.load_combat_nn(_rel_nn):
                    sts.load_combat_nn(_COMBAT_NN_BIN)
except ImportError:
    sts = None
    LIGHTSPEED_AVAILABLE = False


# sts::ScreenState enum integer values (from include/game/GameContext.h)
SCREEN_MAP = {
    0: "NONE",
    1: "EVENT",
    2: "COMBAT_REWARD",
    3: "BOSS_REWARD",
    4: "GRID",
    5: "MAP",
    6: "CHEST",
    7: "REST",
    8: "SHOP_SCREEN",
    9: "BATTLE",
}
# sts::CardSelectScreenType enum integer values
SELECT_PURGE_TYPES = {1, 2, 4}  # TRANSFORM, TRANSFORM_UPGRADE, REMOVE
SELECT_UPGRADE_TYPE = 3
# sts::search::GameAction::RewardsActionType enum values
RTYPE_CARD = 0
RTYPE_GOLD = 1
RTYPE_KEY = 2
RTYPE_POTION = 3
RTYPE_RELIC = 4
RTYPE_CARD_REMOVE = 5
RTYPE_SKIP = 6

REST_LABELS = {0: "rest", 1: "smith", 2: "recall", 3: "lift", 4: "toke", 5: "dig", 6: "proceed"}

EVENT_ID_ALIASES = {
    "Ancient Writing": "Back to Basics",
    "Mindbloom": "MindBloom",
    "NEOW": "Neow Event",
    "Transmorgrifier": "Transmogrifier",
    "Bonfire Spirits": "Bonfire Elementals",
}

EVENT_OPTION_LABELS = {
    "Back to Basics": {0: "Elegance", 1: "Simplicity"},
    "Big Fish": {0: "Banana", 1: "Donut", 2: "Box"},
    "Cursed Tome": {0: "Read", 1: "Leave", 2: "Read", 3: "Read", 4: "Read", 5: "Take", 6: "Stop"},
    "Council of Ghosts": {0: "Accept", 1: "Refuse"},
    "Golden Idol": {0: "Take", 1: "Leave", 2: "Outrun", 3: "Smash", 4: "Hide"},
    "Living Wall": {0: "Forget", 1: "Change", 2: "Grow"},
    "Masked Bandits": {0: "Pay", 1: "Fight"},
    "MindBloom": {0: "I am War", 1: "I am Awake", 2: "I am Rich", 3: "I am Healthy"},
    "Scrap Ooze": {0: "Reach Inside", 1: "Leave"},
    "Shining Light": {0: "Enter", 1: "Leave"},
    "The Library": {0: "Read", 1: "Sleep"},
    "Upgrade Shrine": {0: "Pray", 1: "Leave"},
    "Purifier": {0: "Purify", 1: "Leave"},
    "Transmogrifier": {0: "Transform", 1: "Leave"},
    "Duplicator": {0: "Duplicate", 1: "Leave"},
    "Lab": {0: "Search", 1: "Leave"},
    "Forgotten Altar": {0: "Offer Golden Idol", 1: "Sacrifice", 2: "Desecrate"},
    "Knowing Skull": {0: "Riches", 1: "Success", 2: "A Pick Me Up", 3: "Leave"},
    "Augmenter": {0: "J.A.X.", 1: "Test Subject", 2: "Mutagenic Strength"},
    "Vampires(?)": {0: "Offer Blood Vial", 1: "Accept", 2: "Refuse"},
    "The Mausoleum": {0: "Open Coffin", 1: "Leave"},
    "Winding Halls": {0: "Embrace Madness", 1: "Focus", 2: "Retrace Your Steps"},
    "The Nest": {0: "Smash and Grab", 1: "Stay in Line"},
    "Mysterious Sphere": {0: "Open Sphere", 1: "Leave"},
    "Hypnotizing Colored Mushrooms": {0: "Stomp", 1: "Eat"},
    "Sensory Stone": {0: "Recall 1", 1: "Recall 2", 2: "Recall 3"},
    "The Woman in Blue": {0: "Buy 1 Potion", 1: "Buy 2 Potions", 2: "Buy 3 Potions", 3: "Leave"},
    "The Cleric": {0: "Heal", 1: "Purify", 2: "Leave"},
    "Old Beggar": {0: "Offer Gold", 1: "Leave"},
    "Pleading Vagrant": {0: "Offer Gold", 1: "Rob", 2: "Leave"},
    "The Moai Head": {0: "Jump Inside", 1: "Offer Golden Idol", 2: "Leave"},
    "Tomb of Lord Red Mask": {0: "Don the Mask", 1: "Offer Gold", 2: "Leave"},
    "Dead Adventurer": {0: "Search", 1: "Leave"},
    "Secret Portal": {0: "Enter the Portal", 1: "Leave"},
}


HIGH_VALUE_CHEST_RELICS = frozenset({
    "Incense Burner", "Dead Branch", "Mummified Hand", "TungstenRod", "Torii", "FossilizedHelix",
    "Gambling Chip", "Pocketwatch", "HornCleat", "CaptainsWheel", "Thread and Needle",
    "Kunai", "Shuriken", "Ornamental Fan", "Letter Opener", "Meat on the Bone", "Prayer Wheel",
    "Membership Card", "Paper Frog", "Bag of Preparation", "Anchor", "PreservedInsect",
    "Singing Bowl", "Toxic Egg 2", "Molten Egg 2", "Frozen Egg 2", "Ice Cream", "Lizard Tail",
    "Calipers", "Charon's Ashes", "Sundial", "Pen Nib", "Happy Flower", "Lantern", "Nunchaku",
    "Girya", "Peace Pipe", "Shovel", "Eternal Feather", "Pantograph", "MealTicket", "Red Skull",
    "Orichalcum", "Vajra", "Oddly Smooth Stone", "Bronze Scales", "Centennial Puzzle",
    "Self Forming Clay", "Blood Vial", "Akabeko", "Bag of Marbles", "Ginger", "Turnip",
    "Medical Kit", "OrangePellets", "ClockworkSouvenir", "TheAbacus", "Champion Belt", "Magic Flower",
})

POTION_KEEP_SCORE = {
    "FairyPotion": 100, "GhostInAJar": 96, "GamblersBrew": 92, "CultistPotion": 90,
    "DuplicationPotion": 88, "LiquidMemories": 86, "HeartOfIron": 84, "EntropicBrew": 82,
    "Swift Potion": 78, "Ancient Potion": 76, "Dexterity Potion": 75, "Strength Potion": 74,
    "EssenceOfSteel": 72, "BlessingOfTheForge": 70, "Regen Potion": 68, "LiquidBronze": 66,
    "Energy Potion": 64, "DistilledChaos": 62, "PowerPotion": 60, "BloodPotion": 58,
    "Fruit Juice": 55, "SneckoOil": 54, "ElixirPotion": 50, "SpeedPotion": 48,
    "SteroidPotion": 48, "Block Potion": 46, "AttackPotion": 44, "SkillPotion": 44,
    "ColorlessPotion": 42, "Fire Potion": 36, "Explosive Potion": 36, "FearPotion": 34,
    "Weak Potion": 32, "SmokeBomb": 20,
}

# GameAction(RTYPE_CARD, idx1=0, idx2=5): skip ONLY card pack 0 (triggers Singing Bowl + preserves Prayer Wheel 2nd pack!)
SKIP_CARD_PACK0_BITS = (RTYPE_CARD << 27) | (5 << 8) | 0


def require_lightspeed():
    if not LIGHTSPEED_AVAILABLE:
        raise RuntimeError(
            "sts_lightspeed Python extension (`slaythespire`) is not installed. "
            "Run `powershell -ExecutionPolicy Bypass -File .\\rl\\setup_lightspeed.ps1`."
        )


class LightspeedIroncladEnv:
    """Out-of-combat Gym-style wrapper over C++ sts_lightspeed + MCTS combat search."""

    def __init__(self, seed=1, ascension=20, mcts_sims=400):
        require_lightspeed()
        self.seed = seed
        self.ascension = ascension
        self.agent = sts.Agent()
        self.agent.simulation_count_base = max(50, int(mcts_sims))
        self.agent.boss_simulation_multiplier = 4.0
        self.agent.print_logs = False
        self.gc = None
        self.combat_history = []
        self._last_floor = 0
        self._last_act = 1
        self._last_keys = 0
        self._last_relics = 1
        self._last_deck_size = 10
        self._last_bits = {}

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.gc = sts.GameContext(sts.CharacterClass.IRONCLAD, int(self.seed), int(self.ascension))
        self.combat_history = []
        self._last_floor = 0
        self._last_act = 1
        self._last_keys = 0
        self._last_relics = 1
        self._last_deck_size = 10
        self._last_bits = {}
        self._advance_to_decision()
        state = self._build_state()
        self._last_relics = len(state.get("relics", ()))
        self._last_deck_size = sum(c.get("copies", 1) for c in ((state.get("decision") or {}).get("context", {}).get("deck") or {}).get("cards", ()))
        return state, self._is_done()

    def _is_done(self):
        return self.gc.outcome != sts.GameOutcome.UNDECIDED

    def _run_cpp_combat(self):
        hp_before = int(self.gc.cur_hp)
        floor = int(self.gc.floor_num)
        act = int(self.gc.act)
        room = str(self.gc.cur_room).split(".")[-1]
        self.agent.play_battle(self.gc)
        hp_after = int(self.gc.cur_hp)
        self.combat_history.append({
            "act": act,
            "floor": floor,
            "room_type": "MonsterRoomElite" if room == "ELITE" else "MonsterRoomBoss" if room == "BOSS" else "MonsterRoom",
            "hp_loss": max(0, hp_before - hp_after),
        })

    def _maybe_manage_potions(self, snap, dropped_potions=()):
        """Drink immediate meta-potions (Fruit Juice / Blood Potion when hurt) or swap weak held
        potions for strictly stronger drops using native GameContext potion methods."""
        if not hasattr(self.gc, "rl_drink_potion") or not hasattr(self.gc, "rl_discard_potion"):
            return False
        potions = snap.get("potions") or ()
        has_slot = any(p["id"] == "Potion Slot" for p in potions)
        hp_ratio = snap["cur_hp"] / max(1, snap["max_hp"])
        # Drink Fruit Juice immediately when slots are full or entering Act 3/4 (frees a combat slot + raises Max HP!).
        for idx, p in enumerate(potions):
            pid = p["id"]
            if pid == "Fruit Juice" and (not has_slot or snap["act"] >= 3):
                self.gc.rl_drink_potion(idx)
                return True
            if pid == "BloodPotion" and (not has_slot or snap["floor"] >= 53) and hp_ratio <= 0.78:
                self.gc.rl_drink_potion(idx)
                return True
        # If slots are full and a strictly stronger potion dropped, discard the weakest held potion.
        if not has_slot and dropped_potions:
            best_drop = max((POTION_KEEP_SCORE.get(pid, 35) for pid in dropped_potions), default=0)
            weakest_idx = -1
            weakest_score = 999
            for idx, p in enumerate(potions):
                pid = p["id"]
                if pid in {"Potion Slot", "FairyPotion"}:
                    continue
                sc = POTION_KEEP_SCORE.get(pid, 35)
                if sc < weakest_score:
                    weakest_score = sc
                    weakest_idx = idx
            if weakest_idx >= 0 and best_drop >= weakest_score + 12:
                self.gc.rl_discard_potion(weakest_idx)
                return True
        return False

    def _auto_step_trivial(self, snap):
        """Auto-claim non-strategic forced rewards (gold, relics, emerald key, chest open)
        so RL focuses on strategic decisions (MAP, CARD_REWARD, SHOP, REST, BOSS_REWARD, EVENT, GRID).
        """
        screen_code = snap["screen_state"]
        actions = snap["actions"]
        if not actions:
            return False
        # Open treasure chest automatically unless Cursed Key makes skipping meaningful.
        # In sts_lightspeed GameAction.cpp: idx1 == 0 calls openTreasureRoomChest(), idx1 == 1 leaves.
        if screen_code == 6 and not any(r["id"] == "Cursed Key" for r in snap["relics"]):
            open_act = next((a for a in actions if a["idx1"] == 0), actions[0])
            self.gc.rl_execute_action(open_act["bits"])
            return True
        # Inside COMBAT_REWARD (2), auto-claim gold, emerald key, smart sapphire key vs high-tier chest relics,
        # free relics, and potions (with Fruit Juice / Blood Potion drinking + weak-potion swapping!).
        if screen_code == 2:
            rw = snap["rewards"]
            if self._maybe_manage_potions(snap, rw.get("potions") or ()):
                return True
            has_slot = any(p["id"] == "Potion Slot" for p in snap["potions"])
            # Priority 1: A20 mandatory emerald key (always) + smart sapphire key:
            # Never throw away an S/A-tier chest relic in Act 1 or Act 2 when later guaranteed chests exist!
            take_sapphire = False
            if self.ascension == 20 and rw["sapphire_key"] and not snap["blue_key"]:
                chest_relic = rw["relics"][-1] if rw.get("relics") else None
                if snap["act"] >= 3 or chest_relic not in HIGH_VALUE_CHEST_RELICS:
                    take_sapphire = True
            if self.ascension == 20 and (rw["emerald_key"] or take_sapphire):
                key_act = next((a for a in actions if a["rtype"] == RTYPE_KEY), None)
                if key_act is not None:
                    self.gc.rl_execute_action(key_act["bits"])
                    return True
            # Priority 2: free gold / free relic / free potion if slot available
            for rtype in (RTYPE_GOLD, RTYPE_RELIC, RTYPE_POTION):
                if rtype == RTYPE_POTION and not has_slot:
                    continue
                if rtype == RTYPE_RELIC and take_sapphire:
                    continue
                act = next((a for a in actions if a["rtype"] == rtype), None)
                if act is not None:
                    self.gc.rl_execute_action(act["bits"])
                    return True
            # If no card rewards left, auto-skip/proceed out of reward screen.
            if not rw["card_rewards"]:
                skip_act = next((a for a in actions if a["rtype"] == RTYPE_SKIP), actions[0])
                self.gc.rl_execute_action(skip_act["bits"])
                return True
        return False

    def _advance_to_decision(self):
        guard = 0
        while not self._is_done() and guard < 64:
            guard += 1
            if self.gc.screen_state == sts.ScreenState.BATTLE:
                self._run_cpp_combat()
                continue
            snap = self.gc.rl_snapshot()
            if self._auto_step_trivial(snap):
                continue
            break

    def _build_state(self):
        snap = self.gc.rl_snapshot()
        done = self._is_done()
        screen_code = snap["screen_state"]
        raw_actions = snap["actions"]
        actions = []
        action_bits = []
        screen_state = {}

        if done:
            screen = "GAME_OVER"
            victory = self.gc.outcome == sts.GameOutcome.PLAYER_VICTORY
            screen_state = {"victory": victory}
        elif screen_code == 2 and snap["rewards"]["card_rewards"]:
            # Present the first card reward pack directly as canonical CARD_REWARD!
            screen = "CARD_REWARD"
            pack = snap["rewards"]["card_rewards"][0]
            screen_state = {"cards": pack, "skip_available": True}
            for card_idx, card in enumerate(pack):
                match = next((a for a in raw_actions if a["rtype"] == RTYPE_CARD and a["idx1"] == 0 and a["idx2"] == card_idx), None)
                if match is not None:
                    actions.append({"action": "choose", "index": len(actions), "label": card["name"]})
                    action_bits.append(match["bits"])
            # Use SKIP_CARD_PACK0_BITS (idx1=0, idx2=5) so Singing Bowl triggers (+2 Max HP)
            # AND Prayer Wheel's 2nd card pack is NOT skipped!
            actions.append({"action": "skip"})
            action_bits.append(SKIP_CARD_PACK0_BITS)
        elif screen_code == 5:  # MAP
            screen = "MAP"
            screen_state = {"next_nodes": snap["next_nodes"], "boss_available": snap["boss_available"]}
            if snap["boss_available"]:
                actions.append({"action": "choose", "index": 0, "label": "boss"})
                action_bits.append(raw_actions[0]["bits"] if raw_actions else 0)
            else:
                for a in raw_actions:
                    actions.append({"action": "choose", "index": len(actions), "label": f'x={a["idx1"]}'})
                    action_bits.append(a["bits"])
        elif screen_code == 3:  # BOSS_REWARD
            screen = "BOSS_REWARD"
            screen_state = {"relics": snap["boss_relics"]}
            for a in raw_actions:
                idx = a["idx1"]
                if idx < len(snap["boss_relics"]):
                    actions.append({"action": "choose", "index": idx, "label": snap["boss_relics"][idx]["name"]})
                else:
                    actions.append({"action": "skip"})
                action_bits.append(a["bits"])
        elif screen_code == 7:  # REST
            screen = "REST"
            for a in raw_actions:
                lbl = REST_LABELS.get(a["idx1"], "proceed")
                if lbl == "proceed":
                    actions.append({"action": "proceed"})
                else:
                    actions.append({"action": "choose", "index": len(actions), "label": lbl})
                action_bits.append(a["bits"])
        elif screen_code == 8:  # SHOP_SCREEN
            screen = "SHOP_SCREEN"
            sh = snap["shop"]
            screen_state = {
                "cards": sh.get("cards", []),
                "relics": sh.get("relics", []),
                "potions": sh.get("potions", []),
                "purge_cost": sh.get("purge_cost", 75),
                "purge_available": sh.get("purge_available", False),
            }
            card_by_idx = {c["shop_idx"]: c for c in screen_state["cards"]}
            relic_by_idx = {r["shop_idx"]: r for r in screen_state["relics"]}
            potion_by_idx = {p["shop_idx"]: p for p in screen_state["potions"]}
            for a in raw_actions:
                rt = a["rtype"]
                idx = a["idx1"]
                if rt == RTYPE_SKIP:
                    actions.append({"action": "leave"})
                elif rt == RTYPE_CARD_REMOVE:
                    actions.append({"action": "choose", "index": len(actions), "label": "purge"})
                elif rt == RTYPE_CARD and idx in card_by_idx:
                    actions.append({"action": "choose", "index": len(actions), "label": card_by_idx[idx]["name"]})
                elif rt == RTYPE_RELIC and idx in relic_by_idx:
                    actions.append({"action": "choose", "index": len(actions), "label": relic_by_idx[idx]["name"]})
                elif rt == RTYPE_POTION and idx in potion_by_idx:
                    actions.append({"action": "choose", "index": len(actions), "label": potion_by_idx[idx]["name"]})
                else:
                    actions.append({"action": "choose", "index": len(actions), "label": f"shop_{rt}_{idx}"})
                action_bits.append(a["bits"])
        elif screen_code == 4:  # CARD_SELECT -> GRID
            screen = "GRID"
            csel = snap["card_select"]
            cards = csel.get("cards", [])
            ctype = csel.get("type", 0)
            screen_state = {
                "cards": cards,
                "num_cards": csel.get("count", 1),
                "selected_cards": [],
                "for_upgrade": ctype == SELECT_UPGRADE_TYPE,
                "for_purge": ctype == 4,
                "for_transform": ctype in {1, 2},
            }
            for a in raw_actions:
                idx = a["idx1"]
                lbl = cards[idx]["name"] if 0 <= idx < len(cards) else f"card_{idx}"
                actions.append({"action": "choose", "index": idx, "label": lbl})
                action_bits.append(a["bits"])
        elif screen_code == 6:  # CHEST (Cursed Key decision: idx1==0 opens, idx1==1 leaves)
            screen = "CHEST"
            for a in raw_actions:
                if a["idx1"] == 0:
                    actions.append({"action": "choose", "index": len(actions), "label": "open"})
                else:
                    actions.append({"action": "proceed"})
                action_bits.append(a["bits"])
        else:
            screen = SCREEN_MAP.get(screen_code, "EVENT")
            event_id = EVENT_ID_ALIASES.get(snap["cur_event"], snap["cur_event"])
            label_map = EVENT_OPTION_LABELS.get(event_id, {})
            neow_options = snap.get("neow_options") or []
            opts = []
            for a in raw_actions:
                idx1 = a["idx1"]
                if event_id == "Neow Event" and 0 <= idx1 < len(neow_options):
                    nopt = neow_options[idx1]
                    drawback = (nopt.get("drawback") or "").strip()
                    bonus = (nopt.get("bonus") or "").strip()
                    lbl = f"{drawback} {bonus}".strip() if drawback else bonus
                else:
                    lbl = label_map.get(idx1, f"option_{idx1}")
                opts.append({"choice_index": len(actions), "disabled": False, "text": lbl, "label": lbl})
                actions.append({"action": "choose", "index": len(actions), "label": lbl})
                action_bits.append(a["bits"])
            screen_state = {"event_id": event_id, "options": opts}

        self._last_bits = {
            (a["action"], a.get("index")): bits for a, bits in zip(actions, action_bits)
        }
        keys = {"emerald": snap["green_key"], "ruby": snap["red_key"], "sapphire": snap["blue_key"]}
        raw = {
            "seed": self.seed,
            "class": "IRONCLAD",
            "act": snap["act"],
            "floor": snap["floor"],
            "act_boss": snap["boss"],
            "ascension_level": snap["ascension"],
            "gold": snap["gold"],
            "current_hp": snap["cur_hp"],
            "max_hp": snap["max_hp"],
            "room_type": "EventRoom" if screen == "EVENT" else "MonsterRoom",
            "room_phase": "EVENT" if screen == "EVENT" else "COMPLETE",
            "screen_type": screen,
            "screen_state": screen_state,
            "relics": snap["relics"],
            "potions": snap["potions"],
            "keys": keys,
            "deck": snap["deck"],
            "map": snap["map"],
        }
        decision = decision_context(raw, actions)
        if decision is not None:
            decision["context"]["combat_history"] = list(self.combat_history)
        return {
            "state_id": f"ls-{snap['floor']}-{screen}",
            "in_game": True,
            "ready_for_command": not done,
            "actions": actions,
            "seed": self.seed,
            "class": "IRONCLAD",
            "act": snap["act"],
            "floor": snap["floor"],
            "act_boss": snap["boss"],
            "ascension_level": snap["ascension"],
            "gold": snap["gold"],
            "current_hp": snap["cur_hp"],
            "max_hp": snap["max_hp"],
            "room_type": raw["room_type"],
            "room_phase": raw["room_phase"],
            "screen_type": screen,
            "screen_state": screen_state,
            "relics": snap["relics"],
            "potions": snap["potions"],
            "keys": keys,
            "decision": decision,
        }

    def step(self, option):
        if self._is_done():
            return self._build_state(), 0.0, True, self._info()
        key = (option.get("action"), option.get("index"))
        if key in self._last_bits:
            bits = self._last_bits[key]
        elif self._last_bits:
            bits = next(iter(self._last_bits.values()))
        else:
            bits = 0

        self.gc.rl_execute_action(bits)
        self._advance_to_decision()

        state = self._build_state()
        floor = int(self.gc.floor_num)
        act = int(self.gc.act)
        keys_held = int(bool(self.gc.green_key)) + int(bool(self.gc.red_key)) + int(bool(self.gc.blue_key))
        relic_count = len(state.get("relics", ()))
        deck_cards = ((state.get("decision") or {}).get("context", {}).get("deck") or {}).get("cards", ())
        deck_size = sum(c.get("copies", 1) for c in deck_cards) if deck_cards else self._last_deck_size
        has_corruption = any(c.get("id") == "Corruption" for c in deck_cards)
        done = self._is_done()
        victory = self.gc.outcome == sts.GameOutcome.PLAYER_VICTORY
        heart_victory = victory and floor >= 55

        floor_gain = max(0, floor - self._last_floor)
        relic_gain = max(0, relic_count - self._last_relics)
        # Convex act-weighted floor reward + early/mid relic snowball credit; gentle penalty for
        # bloating beyond 30 cards in Act 2+ (unless Corruption) so decks stay tight for A20 Heart.
        floor_weight = {1: 0.04, 2: 0.09, 3: 0.14}.get(act, 0.22)
        reward = floor_weight * floor_gain
        if act >= 2 and not has_corruption and deck_size > 30 and deck_size > self._last_deck_size:
            reward -= 0.06 * (deck_size - max(30, self._last_deck_size))
        if relic_gain > 0 and act <= 2:
            reward += 0.12 * relic_gain
        if self._last_floor < 51 <= floor:
            # Defeated first A20 Act 3 boss
            reward += 2.5
        if act > self._last_act:
            reward += {1: 1.2, 2: 3.0, 3: 6.0}.get(self._last_act, 3.0)
            if act == 4:
                # Reward entering Act 4 with preserved potions (aligned with SL combat objective).
                held_pots = sum(
                    1 for p in state.get("potions", ())
                    if isinstance(p, dict) and p.get("id") not in {None, "", "Potion Slot"}
                )
                reward += 0.40 * held_pots
        if self._last_floor < 56 <= floor:
            # Defeated Act 4 Spire Shield & Spear, entering The Heart
            reward += 4.5
        if keys_held > self._last_keys:
            reward += 0.5 * (keys_held - self._last_keys)
        if done:
            reward += 45.0 if heart_victory else (5.0 if victory else -1.0)
        self._last_floor = floor
        self._last_act = act
        self._last_keys = keys_held
        self._last_relics = relic_count
        self._last_deck_size = deck_size
        return state, reward, done, self._info()

    def _info(self):
        victory = self.gc.outcome == sts.GameOutcome.PLAYER_VICTORY
        floor = int(self.gc.floor_num)
        return {
            "floor": floor,
            "act": int(self.gc.act),
            "victory": victory,
            "heart_victory": victory and floor >= 55,
        }
