"""Fast Ironclad A20 Heart macro-run simulator emitting canonical game_bridge state dicts.

Used for rapid offline smoke-testing, debugging, and macro-level BC/PPO pre-training before
switching to the 100% RNG-accurate C++ sts_lightspeed simulator (`--env lightspeed`).
"""

from collections import Counter
import math
import random

from decision import decision_context
from run_strategy import (
    ENERGY_RELICS, EXHAUST_SOURCES, MULTI_HIT_ATTACKS, POTION_SHOP_VALUE,
    RELIC_SHOP_VALUE, ROLE_CARDS, STRONG, base_energy, has_exhaust_engine,
    has_strength_scaling, role_counts,
)

# Ironclad card pool: (id, type, cost, rarity)
IRONCLAD_POOL = [
    ("Anger", "ATTACK", 0, "COMMON"),
    ("Armaments", "SKILL", 1, "COMMON"),
    ("Body Slam", "ATTACK", 1, "COMMON"),
    ("Clash", "ATTACK", 0, "COMMON"),
    ("Cleave", "ATTACK", 1, "COMMON"),
    ("Clothesline", "ATTACK", 2, "COMMON"),
    ("Flex", "SKILL", 0, "COMMON"),
    ("Havoc", "SKILL", 1, "COMMON"),
    ("Headbutt", "ATTACK", 1, "COMMON"),
    ("Heavy Blade", "ATTACK", 2, "COMMON"),
    ("Iron Wave", "ATTACK", 1, "COMMON"),
    ("Perfected Strike", "ATTACK", 2, "COMMON"),
    ("Pommel Strike", "ATTACK", 1, "COMMON"),
    ("Shrug It Off", "SKILL", 1, "COMMON"),
    ("Sword Boomerang", "ATTACK", 1, "COMMON"),
    ("Thunderclap", "ATTACK", 1, "COMMON"),
    ("True Grit", "SKILL", 1, "COMMON"),
    ("Twin Strike", "ATTACK", 1, "COMMON"),
    ("Warcry", "SKILL", 0, "COMMON"),
    ("Wild Strike", "ATTACK", 1, "COMMON"),
    ("Battle Trance", "SKILL", 0, "UNCOMMON"),
    ("Blood for Blood", "ATTACK", 4, "UNCOMMON"),
    ("Bloodletting", "SKILL", 0, "UNCOMMON"),
    ("Burning Pact", "SKILL", 1, "UNCOMMON"),
    ("Carnage", "ATTACK", 2, "UNCOMMON"),
    ("Combust", "POWER", 1, "UNCOMMON"),
    ("Dark Embrace", "POWER", 2, "UNCOMMON"),
    ("Disarm", "SKILL", 1, "UNCOMMON"),
    ("Dropkick", "ATTACK", 1, "UNCOMMON"),
    ("Dual Wield", "SKILL", 1, "UNCOMMON"),
    ("Entrench", "SKILL", 2, "UNCOMMON"),
    ("Evolve", "POWER", 1, "UNCOMMON"),
    ("Feel No Pain", "POWER", 1, "UNCOMMON"),
    ("Fire Breathing", "POWER", 1, "UNCOMMON"),
    ("Flame Barrier", "SKILL", 2, "UNCOMMON"),
    ("Ghostly Armor", "SKILL", 1, "UNCOMMON"),
    ("Hemokinesis", "ATTACK", 1, "UNCOMMON"),
    ("Infernal Blade", "SKILL", 1, "UNCOMMON"),
    ("Inflame", "POWER", 1, "UNCOMMON"),
    ("Intimidate", "SKILL", 0, "UNCOMMON"),
    ("Metallicize", "POWER", 1, "UNCOMMON"),
    ("Power Through", "SKILL", 1, "UNCOMMON"),
    ("Pummel", "ATTACK", 1, "UNCOMMON"),
    ("Rage", "SKILL", 0, "UNCOMMON"),
    ("Rampage", "ATTACK", 1, "UNCOMMON"),
    ("Reckless Charge", "ATTACK", 0, "UNCOMMON"),
    ("Rupture", "POWER", 1, "UNCOMMON"),
    ("Second Wind", "SKILL", 1, "UNCOMMON"),
    ("Seeing Red", "SKILL", 1, "UNCOMMON"),
    ("Sentinel", "SKILL", 1, "UNCOMMON"),
    ("Sever Soul", "ATTACK", 2, "UNCOMMON"),
    ("Shockwave", "SKILL", 2, "UNCOMMON"),
    ("Spot Weakness", "SKILL", 1, "UNCOMMON"),
    ("Uppercut", "ATTACK", 2, "UNCOMMON"),
    ("Whirlwind", "ATTACK", -1, "UNCOMMON"),
    ("Barricade", "POWER", 3, "RARE"),
    ("Bludgeon", "ATTACK", 3, "RARE"),
    ("Brutality", "POWER", 0, "RARE"),
    ("Corruption", "POWER", 3, "RARE"),
    ("Demon Form", "POWER", 3, "RARE"),
    ("Double Tap", "SKILL", 1, "RARE"),
    ("Exhume", "SKILL", 1, "RARE"),
    ("Feed", "ATTACK", 1, "RARE"),
    ("Fiend Fire", "ATTACK", 2, "RARE"),
    ("Immolate", "ATTACK", 2, "RARE"),
    ("Impervious", "SKILL", 2, "RARE"),
    ("Juggernaut", "POWER", 2, "RARE"),
    ("Limit Break", "SKILL", 1, "RARE"),
    ("Offering", "SKILL", 0, "RARE"),
    ("Reaper", "ATTACK", 2, "RARE"),
]
CARDS_BY_RARITY = {
    r: [c for c in IRONCLAD_POOL if c[3] == r] for r in ("COMMON", "UNCOMMON", "RARE")
}
BOSS_RELIC_POOL = [
    "Runic Pyramid", "Snecko Eye", "Coffee Dripper", "Fusion Hammer", "Cursed Key",
    "Runic Dome", "Philosopher's Stone", "Sozu", "Ectoplasm", "Velvet Choker",
    "Mark of Pain", "Pandora's Box", "Black Blood", "Runic Cube", "Astrolabe",
    "Empty Cage", "Calling Bell", "Busted Crown", "SlaversCollar", "Black Star", "Tiny House",
]
NORMAL_RELIC_POOL = [
    r for r in RELIC_SHOP_VALUE
    if r not in {"Mark of the Bloom", "Membership Card", "Lee's Waffle", "Medical Kit", "Orrery", "Dolly's Mirror"}
]
POTION_POOL = list(POTION_SHOP_VALUE)
ACT_BOSSES = {
    1: ("Slime Boss", "Hexaghost", "The Guardian"),
    2: ("The Champ", "The Collector", "Automaton"),
    3: ("Awakened One", "Time Eater", "Donu and Deca"),
    4: ("Corrupt Heart",),
}


def _card_obj(card_id, card_type, cost, rarity, upgrades=0):
    return {
        "id": card_id,
        "name": card_id,
        "type": card_type,
        "cost": cost,
        "rarity": rarity,
        "upgrades": upgrades,
    }


class IroncladMacroEnv:
    """Fast A20 Heart macro-run environment using canonical CommunicationMod-compatible state dicts."""

    def __init__(self, seed=1, ascension=20):
        self.seed = seed
        self.ascension = ascension
        self.rng = random.Random(seed)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.act = 1
        self.floor = 0
        self.max_hp = 75 if self.ascension >= 14 else 80
        self.current_hp = int(self.max_hp * 0.9) if self.ascension >= 6 else self.max_hp
        self.gold = 99
        self.relics = [{"id": "Burning Blood", "name": "Burning Blood", "counter": -1}]
        self.potions = [{"id": "Potion Slot", "name": "Potion Slot", "can_use": False, "requires_target": False}
                        for _ in range(2 if self.ascension >= 11 else 3)]
        self.keys = {"emerald": False, "ruby": False, "sapphire": False}
        self.deck = (
            [_card_obj("Strike_R", "ATTACK", 1, "BASIC") for _ in range(5)]
            + [_card_obj("Defend_R", "SKILL", 1, "BASIC") for _ in range(4)]
            + [_card_obj("Bash", "ATTACK", 2, "BASIC")]
        )
        if self.ascension >= 10:
            self.deck.append(_card_obj("AscendersBane", "CURSE", -2, "CURSE"))
        self.combat_history = []
        self.act_boss = self.rng.choice(ACT_BOSSES[1])
        self.done = False
        self.victory = False
        self.heart_victory = False
        self.map_nodes = []
        self.curr_pos = None
        self.pending = []  # queue of (screen_type, screen_state)
        self.purge_cost = 75
        self._build_act_map()
        # Start on Act 1 Map (after a quick Neow blessing screen)
        self.screen_type = "EVENT"
        self.screen_state = {
            "event_id": "Neow Event",
            "options": [
                {"choice_index": 0, "disabled": False, "text": "Obtain a random common relic", "label": "Obtain a random common relic"},
                {"choice_index": 1, "disabled": False, "text": "Max HP +8", "label": "Max HP +8"},
                {"choice_index": 2, "disabled": False, "text": "Obtain 100 Gold", "label": "Obtain 100 Gold"},
            ],
        }
        return self._build_state(), False

    def _relic_ids(self):
        return {r["id"] for r in self.relics}

    def _build_act_map(self):
        # 15-row simplified STS DAG with 4 lanes, treasure at row 8, campfire at row 14, burning elite if needed.
        self.map_nodes = []
        rows = 15
        cols = 4
        grid = {}
        for y in range(rows):
            for x in range(cols):
                if y == 0:
                    sym = "M"
                elif y == 8:
                    sym = "T"
                elif y == 14:
                    sym = "R"
                else:
                    roll = self.rng.random()
                    if y >= 5 and roll < 0.22:
                        sym = "E"
                    elif roll < 0.50:
                        sym = "M"
                    elif roll < 0.72:
                        sym = "?"
                    elif roll < 0.88 and y >= 4:
                        sym = "R"
                    else:
                        sym = "$"
                node = {"x": x, "y": y, "symbol": sym, "burning_elite": False, "children": []}
                grid[(x, y)] = node
                self.map_nodes.append(node)
        for y in range(rows - 1):
            for x in range(cols):
                targets = [nx for nx in (x - 1, x, x + 1) if 0 <= nx < cols]
                picked = sorted(set(self.rng.sample(targets, k=min(len(targets), self.rng.choice((1, 2))))))
                grid[(x, y)]["children"] = [{"x": nx, "y": y + 1} for nx in picked]
        if not self.keys["emerald"]:
            elites = [n for n in self.map_nodes if n["symbol"] == "E"]
            if elites:
                self.rng.choice(elites)["burning_elite"] = True
            else:
                grid[(1, 10)]["symbol"] = "E"
                grid[(1, 10)]["burning_elite"] = True
        self.curr_pos = None

    def _next_map_nodes(self):
        if self.curr_pos is None:
            return [n for n in self.map_nodes if n["y"] == 0]
        curr = next((n for n in self.map_nodes if (n["x"], n["y"]) == self.curr_pos), None)
        if curr is None:
            return []
        child_pos = {(c["x"], c["y"]) for c in curr["children"]}
        return [n for n in self.map_nodes if (n["x"], n["y"]) in child_pos]

    def _roll_card(self, rare_chance=0.08, uncommon_chance=0.37):
        r = self.rng.random()
        rarity = "RARE" if r < rare_chance else "UNCOMMON" if r < rare_chance + uncommon_chance else "COMMON"
        cid, ctype, cost, rar = self.rng.choice(CARDS_BY_RARITY[rarity])
        upg = 1 if (self.act >= 2 and self.rng.random() < (0.15 if self.act == 2 else 0.30)) else 0
        return _card_obj(cid, ctype, cost, rar, upg)

    def _offer_cards(self, count=3, rare_chance=0.08):
        seen = set()
        cards = []
        while len(cards) < count:
            card = self._roll_card(rare_chance=rare_chance)
            if card["id"] not in seen:
                seen.add(card["id"])
                cards.append(card)
        return cards

    def _deck_combat_power(self, is_elite=False, is_boss=False, is_heart=False):
        """Estimate effective combat power from deck composition, synergies, upgrades, and relics."""
        counts = Counter(c["id"] for c in self.deck)
        relics = self._relic_ids()
        roles = role_counts(counts)
        size = max(1, len(self.deck))
        energy = base_energy({"relics": self.relics})
        upgrades = sum(c.get("upgrades", 0) for c in self.deck)
        curses = sum(1 for c in self.deck if c["type"] == "CURSE")

        # Core components
        power = 10.0 + (energy - 3) * 7.0 + min(10, upgrades) * 0.9 - curses * 2.2
        power += min(5, roles["damage"]) * 2.2 + min(6, roles["block"]) * 2.4
        power += min(3, roles["area"]) * 2.0 + min(4, roles["scaling"]) * 3.2
        power += min(4, roles["draw"]) * 2.2 + min(3, roles["energy"]) * 1.8

        # High-value synergies (mirroring real STS1 A20 power spikes)
        if has_exhaust_engine(counts, relics):
            power += 5.0 + 4.0 * (counts["Feel No Pain"] > 0) + 4.0 * (counts["Dark Embrace"] > 0)
        if counts["Corruption"] > 0 and "Dead Branch" in relics:
            power += 18.0
        elif counts["Corruption"] > 0:
            power += 6.5
        if has_strength_scaling(counts, relics):
            power += 4.5 + 3.5 * any(counts[c] for c in MULTI_HIT_ATTACKS)
        if "Snecko Eye" in relics and "Runic Pyramid" in relics:
            power -= 14.0  # Classic hand-clog disaster
        elif "Snecko Eye" in relics:
            high_cost = sum(1 for c in self.deck if isinstance(c["cost"], int) and c["cost"] >= 2)
            power += min(10.0, high_cost * 1.4)
        elif "Runic Pyramid" in relics:
            power += 7.0

        # Relic power
        strong_relics = relics & {"Incense Burner", "Tungsten Rod", "Torii", "Fossilized Helix", "Mummified Hand",
                                  "Gambling Chip", "Bag of Preparation", "Paper Frog", "Charon's Ashes", "Pocketwatch"}
        power += len(strong_relics) * 2.8
        if is_elite and "PreservedInsect" in relics:
            power += 6.0
        if is_elite and "Sling" in relics:
            power += 4.0

        # Dilution penalty for bloated starter-heavy decks
        strikes = counts["Strike_R"]
        if size > 26 and counts["Corruption"] == 0:
            power -= (size - 26) * 0.45
        power -= max(0, strikes - 3) * 0.7

        # Boss / Heart checks
        if is_heart:
            heart_check = (
                4.0 * (counts["Feel No Pain"] > 0 or "Tungsten Rod" in relics or "Torii" in relics)
                + 4.0 * (counts["Disarm"] > 0 or counts["Flame Barrier"] > 0 or counts["Impervious"] > 0)
                + 3.5 * (roles["status_clear"] > 0 or "Medical Kit" in relics)
                + 4.0 * (roles["scaling"] >= 2 or counts["Corruption"] > 0)
            )
            power += heart_check - 10.0
        elif is_boss and self.act == 1 and self.act_boss == "Slime Boss" and roles["area"] == 0:
            power -= 4.0
        return power

    def _resolve_combat(self, kind):
        # kind: "M", "E", "B", "SPEAR", "HEART"
        relics = self._relic_ids()
        is_elite = kind == "E"
        is_boss = kind in {"B", "SPEAR", "HEART"}
        is_heart = kind == "HEART"
        power = self._deck_combat_power(is_elite=is_elite, is_boss=is_boss, is_heart=is_heart)

        if kind == "M":
            req = 15.0 + self.floor * 0.85 + (self.act - 1) * 5.0
        elif kind == "E":
            req = 26.0 + self.floor * 0.95 + (self.act - 1) * 8.0
        elif kind == "B":
            req = 28.0 + self.act * 14.0
        elif kind == "SPEAR":
            req = 68.0
        else:  # HEART
            req = 78.0

        # Use a potion automatically when threat is high (simulates C++ combat solver using potions)
        used_potion = False
        if (is_elite or is_boss) and req - power > 4.0:
            for i, p in enumerate(self.potions):
                if p["id"] != "Potion Slot":
                    self.potions[i] = {"id": "Potion Slot", "name": "Potion Slot", "can_use": False, "requires_target": False}
                    power += 9.0
                    used_potion = True
                    break

        if is_boss and "Pantograph" in relics and "Mark of the Bloom" not in relics:
            self.current_hp = min(self.max_hp, self.current_hp + 25)

        gap = req - power + self.rng.gauss(0.0, 3.0)
        base_dmg = max(0.0, 5.0 + gap * 1.45) if kind == "M" else max(2.0, 12.0 + gap * 2.1)
        hp_before = self.current_hp
        self.current_hp -= int(round(base_dmg))

        if self.current_hp <= 0:
            if "Lizard Tail" in relics and "Mark of the Bloom" not in relics:
                self.relics = [r for r in self.relics if r["id"] != "Lizard Tail"]
                self.current_hp = max(1, self.max_hp // 2)
            else:
                self.current_hp = 0
                self.done = True
                return -1.0

        # Post-combat sustain
        if "Mark of the Bloom" not in relics:
            heal = (6 if "Burning Blood" in relics else 0) + (12 if "Black Blood" in relics else 0)
            if any(c["id"] == "Reaper" for c in self.deck) and has_strength_scaling(Counter(c["id"] for c in self.deck), relics):
                heal += 10
            if "Meat on the Bone" in relics and self.current_hp <= self.max_hp * 0.5:
                heal += 12
            self.current_hp = min(self.max_hp, self.current_hp + heal)
        if any(c["id"] == "Feed" for c in self.deck) and self.rng.random() < 0.65:
            self.max_hp += 3
            self.current_hp = min(self.max_hp, self.current_hp + 3)

        net_loss = max(0, hp_before - self.current_hp)
        self.combat_history.append({
            "act": self.act,
            "floor": self.floor,
            "room_type": "MonsterRoomElite" if is_elite else "MonsterRoomBoss" if is_boss else "MonsterRoom",
            "hp_loss": net_loss,
        })
        if "Ectoplasm" not in relics:
            self.gold += 16 if kind == "M" else 30 if kind == "E" else 90 if kind == "B" else 0
        if self.rng.random() < (0.45 if is_elite else 0.25):
            for i, p in enumerate(self.potions):
                if p["id"] == "Potion Slot":
                    pid = self.rng.choice(POTION_POOL)
                    self.potions[i] = {"id": pid, "name": pid, "can_use": True, "requires_target": False}
                    break
        if is_elite:
            self._gain_random_relic()
            if "Black Star" in relics:
                self._gain_random_relic()
        reward = 0.02 + 0.005 * (self.current_hp / max(1, self.max_hp))
        if kind == "B":
            reward += 0.5 * self.act
        elif kind == "SPEAR":
            reward += 1.0
        elif kind == "HEART":
            self.done = True
            self.victory = True
            self.heart_victory = True
            return 5.0
        return reward

    def _gain_random_relic(self):
        owned = self._relic_ids()
        avail = [r for r in NORMAL_RELIC_POOL if r not in owned]
        if avail:
            rid = self.rng.choice(avail)
            self.relics.append({"id": rid, "name": rid, "counter": 2 if rid == "Omamori" else -1})

    def _enter_map_or_pending(self):
        if self.done:
            self.screen_type = "GAME_OVER"
            self.screen_state = {"victory": self.victory}
            return
        if self.pending:
            self.screen_type, self.screen_state = self.pending.pop(0)
            return
        next_nodes = self._next_map_nodes()
        if not next_nodes:
            self.screen_type = "MAP"
            self.screen_state = {"boss_available": True, "next_nodes": []}
        else:
            self.screen_type = "MAP"
            self.screen_state = {"boss_available": False, "next_nodes": next_nodes}

    def _build_actions(self):
        if self.done:
            return []
        st = self.screen_type
        ss = self.screen_state
        if st == "MAP":
            if ss.get("boss_available"):
                return [{"action": "choose", "index": 0, "label": "boss"}]
            return [{"action": "choose", "index": i, "label": f'x={n["x"]}'} for i, n in enumerate(ss["next_nodes"])]
        if st == "CARD_REWARD":
            acts = [{"action": "choose", "index": i, "label": c["name"]} for i, c in enumerate(ss["cards"])]
            acts.append({"action": "skip"})
            return acts
        if st == "BOSS_REWARD":
            return [{"action": "choose", "index": i, "label": r["id"]} for i, r in enumerate(ss["relics"])]
        if st == "REST":
            acts = []
            relics = self._relic_ids()
            idx = 0
            if "Coffee Dripper" not in relics:
                acts.append({"action": "choose", "index": idx, "label": "rest"})
                idx += 1
            if "Fusion Hammer" not in relics:
                acts.append({"action": "choose", "index": idx, "label": "smith"})
                idx += 1
            if not self.keys["ruby"]:
                acts.append({"action": "choose", "index": idx, "label": "recall"})
            return acts
        if st == "SHOP_SCREEN":
            acts = []
            idx = 0
            if ss.get("purge_available") and self.gold >= ss.get("purge_cost", 75):
                acts.append({"action": "choose", "index": idx, "label": "purge"})
                idx += 1
            for group in ("cards", "relics", "potions"):
                for item in ss.get(group, ()):
                    if item["price"] <= self.gold:
                        acts.append({"action": "choose", "index": idx, "label": item["name"]})
                        idx += 1
            acts.append({"action": "leave"})
            return acts
        if st == "GRID":
            return [{"action": "choose", "index": i, "label": c["name"]} for i, c in enumerate(ss["cards"])]
        if st == "EVENT":
            return [{"action": "choose", "index": o["choice_index"], "label": o["label"]}
                    for o in ss.get("options", ()) if not o.get("disabled")]
        return []

    def _build_state(self):
        actions = self._build_actions()
        raw = {
            "seed": self.seed,
            "class": "IRONCLAD",
            "act": self.act,
            "floor": self.floor,
            "act_boss": self.act_boss,
            "ascension_level": self.ascension,
            "gold": self.gold,
            "current_hp": self.current_hp,
            "max_hp": self.max_hp,
            "room_type": "EventRoom" if self.screen_type == "EVENT" else "MonsterRoom",
            "room_phase": "EVENT" if self.screen_type == "EVENT" else "COMPLETE",
            "screen_type": self.screen_type,
            "screen_state": self.screen_state,
            "relics": list(self.relics),
            "potions": list(self.potions),
            "keys": dict(self.keys),
            "deck": list(self.deck),
            "map": self.map_nodes,
        }
        decision = decision_context(raw, actions)
        if decision is not None:
            decision["context"]["combat_history"] = list(self.combat_history)
        return {
            "state_id": f"sim-{self.floor}-{self.screen_type}",
            "in_game": True,
            "ready_for_command": not self.done,
            "actions": actions,
            "seed": self.seed,
            "class": "IRONCLAD",
            "act": self.act,
            "floor": self.floor,
            "act_boss": self.act_boss,
            "ascension_level": self.ascension,
            "gold": self.gold,
            "current_hp": self.current_hp,
            "max_hp": self.max_hp,
            "room_type": raw["room_type"],
            "room_phase": raw["room_phase"],
            "screen_type": self.screen_type,
            "screen_state": self.screen_state,
            "relics": list(self.relics),
            "potions": list(self.potions),
            "keys": dict(self.keys),
            "decision": decision,
        }

    def step(self, option):
        if self.done:
            return self._build_state(), 0.0, True, self._info()
        reward = 0.0
        st = self.screen_type
        ss = self.screen_state
        cmd = option["action"]
        idx = option.get("index")
        token = option.get("token", cmd)

        if st == "EVENT":
            event_id = ss.get("event_id")
            if event_id == "Neow Event":
                if idx == 0:
                    self._gain_random_relic()
                elif idx == 1:
                    self.max_hp += 8
                    self.current_hp += 8
                else:
                    self.gold += 100
            elif event_id == "Big Fish":
                if idx == 0 and "Mark of the Bloom" not in self._relic_ids():
                    self.current_hp = min(self.max_hp, self.current_hp + self.max_hp // 3)
                elif idx == 1:
                    self.max_hp += 5
                    self.current_hp += 5
                else:
                    self._gain_random_relic()
                    self.deck.append(_card_obj("Regret", "CURSE", -2, "CURSE"))
            elif event_id == "MindBloom":
                if idx == 0:
                    reward += self._resolve_combat("E")
                    if not self.done:
                        self._gain_random_relic()
                        self.gold += 100
                elif idx == 1:
                    for c in self.deck:
                        if c["type"] != "CURSE":
                            c["upgrades"] = max(1, c["upgrades"])
                    self.relics.append({"id": "Mark of the Bloom", "name": "Mark of the Bloom", "counter": -1})
            elif event_id == "Shining Light":
                if idx == 0:
                    self.current_hp = max(1, self.current_hp - int(self.max_hp * 0.30))
                    elig = [c for c in self.deck if c["type"] != "CURSE" and not c["upgrades"]]
                    for c in self.rng.sample(elig, k=min(2, len(elig))):
                        c["upgrades"] = 1
            elif event_id == "Ghosts":
                if idx == 0:
                    self.max_hp = max(10, self.max_hp // 2)
                    self.current_hp = min(self.current_hp, self.max_hp)
                    for _ in range(3):
                        self.deck.append(_card_obj("Apparition", "SKILL", 1, "SPECIAL"))
            self._enter_map_or_pending()

        elif st == "MAP":
            if ss.get("boss_available"):
                self.floor += 1
                reward += self._resolve_combat("B")
                if not self.done:
                    if self.act < 3:
                        self.pending.append(("CARD_REWARD", {"cards": self._offer_cards(3, rare_chance=1.0), "skip_available": True}))
                        boss_relics = [{"id": r} for r in self.rng.sample([r for r in BOSS_RELIC_POOL if r not in self._relic_ids()], k=3)]
                        self.pending.append(("BOSS_REWARD", {"relics": boss_relics}))
                        self.act += 1
                        self.floor += 1
                        if "Mark of the Bloom" not in self._relic_ids():
                            missing = self.max_hp - self.current_hp
                            self.current_hp += int(missing * 0.75)
                        self.act_boss = self.rng.choice(ACT_BOSSES[self.act])
                        self._build_act_map()
                    else:
                        # A20 Double Boss in Act 3
                        reward += self._resolve_combat("B")
                        if not self.done:
                            if all(self.keys.values()):
                                self.act = 4
                                self.act_boss = "Corrupt Heart"
                                self.floor = 54
                                reward += self._resolve_combat("SPEAR")
                                if not self.done:
                                    self.floor = 55
                                    reward += self._resolve_combat("HEART")
                            else:
                                self.done = True
                                self.victory = True
                self._enter_map_or_pending()
            else:
                node = ss["next_nodes"][idx]
                self.curr_pos = (node["x"], node["y"])
                self.floor += 1
                sym = node["symbol"]
                if sym == "M":
                    reward += self._resolve_combat("M")
                    if not self.done:
                        self.pending.append(("CARD_REWARD", {"cards": self._offer_cards(3, rare_chance=0.06), "skip_available": True}))
                elif sym == "E":
                    reward += self._resolve_combat("E")
                    if not self.done:
                        if node.get("burning_elite") and not self.keys["emerald"]:
                            self.keys["emerald"] = True
                            reward += 0.15
                        self.pending.append(("CARD_REWARD", {"cards": self._offer_cards(3, rare_chance=0.18), "skip_available": True}))
                elif sym == "T":
                    if not self.keys["sapphire"]:
                        self.keys["sapphire"] = True
                        reward += 0.15
                    else:
                        self._gain_random_relic()
                elif sym == "R":
                    self.pending.append(("REST", {}))
                elif sym == "$":
                    if "Meal Ticket" in self._relic_ids() and "Mark of the Bloom" not in self._relic_ids():
                        self.current_hp = min(self.max_hp, self.current_hp + 15)
                    cards = [{**c, "price": 50 if c["rarity"] == "COMMON" else 80 if c["rarity"] == "UNCOMMON" else 150}
                             for c in self._offer_cards(4, rare_chance=0.12)]
                    owned = self._relic_ids()
                    r_pool = [r for r in RELIC_SHOP_VALUE if r not in owned]
                    relics_stock = [{"id": r, "name": r, "price": self.rng.randint(150, 290)}
                                    for r in self.rng.sample(r_pool, k=min(2, len(r_pool)))]
                    pots = [{"id": p, "name": p, "price": self.rng.randint(50, 85)}
                            for p in self.rng.sample(POTION_POOL, k=2)]
                    self.pending.append(("SHOP_SCREEN", {
                        "cards": cards, "relics": relics_stock, "potions": pots,
                        "purge_available": True, "purge_cost": self.purge_cost,
                    }))
                else:  # "?"
                    ev = self.rng.choice(("Big Fish", "Shining Light", "Ghosts" if self.act == 2 else "Big Fish", "MindBloom" if self.act == 3 else "Shining Light"))
                    if ev == "Big Fish":
                        opts = [
                            {"choice_index": 0, "disabled": False, "text": "Heal 1/3 HP", "label": "Banana"},
                            {"choice_index": 1, "disabled": False, "text": "Max HP +5", "label": "Donut"},
                            {"choice_index": 2, "disabled": False, "text": "Relic + Regret", "label": "Box"},
                        ]
                    elif ev == "Shining Light":
                        opts = [
                            {"choice_index": 0, "disabled": False, "text": "Lose 30% HP, upgrade 2 cards", "label": "Enter"},
                            {"choice_index": 1, "disabled": False, "text": "Leave", "label": "Leave"},
                        ]
                    elif ev == "Ghosts":
                        opts = [
                            {"choice_index": 0, "disabled": False, "text": "Lose 50% Max HP, gain 3 Apparitions", "label": "Accept"},
                            {"choice_index": 1, "disabled": False, "text": "Leave", "label": "Refuse"},
                        ]
                    else:
                        opts = [
                            {"choice_index": 0, "disabled": False, "text": "Fight Act 1 Boss for Rare Relic", "label": "I am War"},
                            {"choice_index": 1, "disabled": False, "text": "Upgrade all cards, Mark of the Bloom", "label": "I am Awake"},
                        ]
                    self.pending.append(("EVENT", {"event_id": ev, "options": opts}))
                self._enter_map_or_pending()

        elif st == "CARD_REWARD":
            if cmd == "choose" and idx is not None and idx < len(ss["cards"]):
                self.deck.append(dict(ss["cards"][idx]))
            self._enter_map_or_pending()

        elif st == "BOSS_REWARD":
            if cmd == "choose" and idx is not None and idx < len(ss["relics"]):
                rid = ss["relics"][idx]["id"]
                self.relics.append({"id": rid, "name": rid, "counter": -1})
            self._enter_map_or_pending()

        elif st == "REST":
            if token == "choose:rest" and "Mark of the Bloom" not in self._relic_ids():
                heal = int(self.max_hp * 0.30) + (15 if "Regal Pillow" in self._relic_ids() else 0)
                self.current_hp = min(self.max_hp, self.current_hp + heal)
                self._enter_map_or_pending()
            elif token == "choose:recall":
                self.keys["ruby"] = True
                reward += 0.15
                self._enter_map_or_pending()
            elif token == "choose:smith":
                upgradable = [c for c in self.deck if c["type"] != "CURSE" and not c["upgrades"]]
                if upgradable:
                    self.screen_type = "GRID"
                    self.screen_state = {"for_upgrade": True, "cards": upgradable, "num_cards": 1, "selected_cards": []}
                else:
                    self._enter_map_or_pending()
            else:
                self._enter_map_or_pending()

        elif st == "SHOP_SCREEN":
            if cmd in {"leave", "return", "cancel"}:
                self._enter_map_or_pending()
            elif token == "choose:purge":
                self.gold -= ss["purge_cost"]
                self.purge_cost += 25
                ss["purge_available"] = False
                purgeable = [c for c in self.deck if c["id"] != "AscendersBane"]
                if purgeable:
                    self.pending.insert(0, ("SHOP_SCREEN", ss))
                    self.screen_type = "GRID"
                    self.screen_state = {"for_purge": True, "cards": purgeable, "num_cards": 1, "selected_cards": []}
                else:
                    self._enter_map_or_pending()
            else:
                name = token.removeprefix("choose:")
                bought = False
                for group in ("cards", "relics", "potions"):
                    for i, item in enumerate(ss.get(group, ())):
                        if item["name"].casefold() == name and item["price"] <= self.gold:
                            self.gold -= item["price"]
                            ss[group].pop(i)
                            if group == "cards":
                                self.deck.append({k: v for k, v in item.items() if k != "price"})
                            elif group == "relics":
                                self.relics.append({"id": item["id"], "name": item["name"], "counter": -1})
                            else:
                                for pi, p in enumerate(self.potions):
                                    if p["id"] == "Potion Slot":
                                        self.potions[pi] = {"id": item["id"], "name": item["name"], "can_use": True, "requires_target": False}
                                        break
                            bought = True
                            break
                    if bought:
                        break
                if not bought:
                    self._enter_map_or_pending()

        elif st == "GRID":
            if cmd == "choose" and idx is not None and idx < len(ss["cards"]):
                target = ss["cards"][idx]
                if ss.get("for_upgrade"):
                    target["upgrades"] = target.get("upgrades", 0) + 1
                elif ss.get("for_purge"):
                    if target in self.deck:
                        self.deck.remove(target)
            self._enter_map_or_pending()

        return self._build_state(), reward, self.done, self._info()

    def _info(self):
        return {
            "floor": self.floor,
            "act": self.act,
            "victory": self.victory,
            "heart_victory": self.heart_victory,
            "keys": dict(self.keys),
            "hp": self.current_hp,
        }
