"""Solver-free 4-character tactical in-combat policy (plus optional neural CombatNet hook)."""

from canonical_ids import canonical_card_base, canonical_relic_id
from local_policy import combat_selection_action


# High-priority setup powers/skills that snowball fights when played early.
SETUP_POWERS = {
    # Ironclad
    "Apotheosis": 9.5, "Corruption": 9.0, "Dark Embrace": 8.0, "Feel No Pain": 8.0,
    "Barricade": 7.8, "Demon Form": 7.5, "Evolve": 7.2, "Inflame": 7.0,
    "Metallicize": 6.5, "Juggernaut": 6.2, "Rupture": 5.8, "Brutality": 5.8,
    "Combust": 5.5, "Fire Breathing": 5.2, "Berserk": 6.0,
    # Silent
    "Wraith Form v2": 8.8, "After Image": 8.2, "Footwork": 8.0, "Well Laid Plans": 7.8,
    "Noxious Fumes": 7.5, "Accuracy": 7.2, "Envenom": 6.5, "Tools of the Trade": 6.8,
    "A Thousand Cuts": 6.4, "Caltrops": 6.5, "Infinite Blades": 5.8,
    # Defect
    "Echo Form": 9.2, "Biased Cognition": 8.6, "Defragment": 8.5, "Electrodynamics": 8.3,
    "Capacitor": 7.4, "Loop": 7.3, "Buffer": 7.6, "Self Repair": 7.5,
    "Creative AI": 7.0, "Machine Learning": 6.6, "Static Discharge": 6.2, "Storm": 6.0, "Heatsinks": 6.2,
    # Watcher
    "MentalFortress": 8.6, "Adaptation": 8.5, "Wireheading": 7.6,
    "Devotion": 7.4, "Establishment": 7.0, "LikeWater": 6.8, "Fasting2": 7.2,
    "DevaForm": 7.0, "Omega": 8.8, "Nirvana": 6.5, "Study": 5.8, "BattleHymn": 6.0,
}

ENERGY_AND_DRAW = {
    "Offering", "Adrenaline", "Seeing Red", "Bloodletting", "Battle Trance", "Scrawl",
    "Seek", "Master of Strategy", "Acrobatics", "Prepared", "Calculated Gamble", "Backflip",
    "Coolheaded", "Skim", "Compile Driver", "Fission", "Turbo", "Aggregate", "Double Energy",
    "Reboot", "EmptyMind", "InnerPeace", "CutThroughFate", "Miracle", "Finesse", "FlashOfSteel",
    "Burning Pact", "Pommel Strike", "Shrug It Off", "Dark Shackles", "Secret Technique", "Secret Weapon",
    "Steam Power",
}

# Core non-direct-damage/block functional skills across all 4 characters so they never tie end_turn (0.0).
UTILITY_SKILLS = {
    # Ironclad
    "Spot Weakness": 5.8, "Limit Break": 6.2, "Exhume": 5.2, "Double Tap": 4.8,
    "Dual Wield": 4.2, "Entrench": 4.5, "Flex": 3.8, "Infernal Blade": 3.5, "Warcry": 2.4,
    # Silent
    "Blade Dance": 6.6, "Deadly Poison": 5.4, "Bouncing Flask": 6.2, "Crippling Poison": 6.4,
    "Corpse Explosion": 6.8, "Terror": 6.5, "Phantasmal Killer": 6.0, "Burst": 5.6,
    "Night Terror": 5.8, "Venomology": 12.0, "Malaise": 6.8, "Cloak And Dagger": 5.2,
    "Escape Plan": 3.5, "Calculated Gamble": 4.8, "Outmaneuver": 3.6, "Blur": 4.6,
    "Doppelganger": 4.4, "Bullet Time": 5.0, "Distraction": 3.0,
    # Defect
    "Zap": 5.2, "Dualcast": 6.0, "Tempest": 5.6, "Rainbow": 6.4, "Darkness": 5.4,
    "Chill": 6.2, "Chaos": 4.8, "Fusion": 5.8, "Consume": 6.2, "Multi-Cast": 5.6,
    "Recursion": 4.8, "Hologram": 5.2, "Amplify": 4.5, "Recycle": 3.6, "White Noise": 4.4,
    "Auto Shields": 4.5, "Force Field": 4.2, "Stack": 3.8, "Steam": 4.6,
    # Watcher
    "Omniscience": 8.0, "Wish": 6.8, "ClearTheMind": 4.8, "Crescendo": 4.8, "Vengeance": 5.8,
    "Prostrate": 4.6, "Pray": 5.2, "Worship": 5.0, "Collect": 4.2, "WreathOfFlame": 4.4,
    "ForeignInfluence": 4.2, "Swivel": 4.5, "Alpha": 5.2, "Beta": 5.8, "Perseverance": 4.2,
    "Evaluate": 4.8, "Crescendo": 4.6,
}

VULN_CARDS = {"Bash", "Shockwave", "Uppercut", "Thunderclap", "Terror", "Beam Cell", "Trip", "Indignation", "CrushJoints"}
WEAK_AND_MITIGATION = {
    "Disarm", "Shockwave", "Intimidate", "Clothesline", "Uppercut", "Dark Shackles", "Blind",
    "Malaise", "PiercingWail", "Leg Sweep", "Neutralize", "Sucker Punch", "Crippling Poison",
    "Go for the Eyes", "TalkToTheHand", "SashWhip", "WaveOfTheHand",
}
AOE_CARDS = {
    "Immolate", "Whirlwind", "Cleave", "Reaper", "Shockwave", "Thunderclap", "Intimidate",
    "Die Die Die", "All Out Attack", "Dagger Spray", "Corpse Explosion", "Crippling Poison", "PiercingWail",
    "Electrodynamics", "Doom and Gloom", "Sweeping Beam", "Hyperbeam", "Blizzard",
    "Conclude", "Consecrate", "BowlingBash",
}
MULTI_HIT_CARDS = {
    "Pummel", "Sword Boomerang", "Twin Strike", "Whirlwind", "Fiend Fire", "Reaper",
    "Riddle With Holes", "Glass Knife", "Skewer", "Finisher", "Eviscerate",
    "Rip and Tear", "Barrage", "Thunder Strike", "Tantrum", "Ragnarok", "BowlingBash",
}
WRATH_ENTRY = {"Eruption", "Tantrum", "Indignation", "Crescendo", "Vengeance"}
WRATH_EXIT = {"Vigilance", "FearNoEvil", "InnerPeace", "Meditate", "ClearTheMind", "EmptyFist", "EmptyBody", "EmptyMind"}
END_OF_TURN_CARDS = {"Vault", "Conclude", "Meditate", "PressTheAttack"}
POISON_APPLIERS = {"Deadly Poison", "Bouncing Flask", "Poisoned Stab", "Crippling Poison", "Corpse Explosion", "Noxious Fumes"}

DEFENSIVE_POTIONS = {
    "GhostInAJar": 9.5, "HeartOfIron": 8.2, "Dexterity Potion": 8.0, "Block Potion": 7.5,
    "EssenceOfSteel": 7.8, "Weak Potion": 7.2, "Ancient Potion": 7.0, "LiquidBronze": 7.0,
    "Regen Potion": 8.0, "BloodPotion": 7.5, "SpeedPotion": 6.8,
}
OFFENSIVE_BOSS_POTIONS = {
    "CultistPotion": 9.5, "DuplicationPotion": 8.8, "Strength Potion": 8.2, "PowerPotion": 7.8,
    "Energy Potion": 7.5, "Swift Potion": 7.5, "GamblersBrew": 7.8, "LiquidMemories": 8.0,
    "DistilledChaos": 7.6, "FearPotion": 7.2, "Fire Potion": 7.0, "Explosive Potion": 7.0,
    "AttackPotion": 6.8, "SkillPotion": 6.8, "SteroidPotion": 7.2, "BlessingOfTheForge": 8.0,
    "EntropicBrew": 7.0, "ColorlessPotion": 6.5, "FocusPotion": 8.8, "Ambrosia": 9.2,
    "StancePotion": 7.5, "Poison Potion": 7.0, "CunningPotion": 7.0, "PotionOfCapacity": 8.2,
}
PREMIUM_HEART_POTIONS = frozenset({
    "GhostInAJar", "CultistPotion", "DuplicationPotion", "GamblersBrew", "LiquidMemories",
    "Swift Potion", "Ambrosia", "FocusPotion", "HeartOfIron", "EntropicBrew",
    "Ancient Potion", "BlessingOfTheForge", "Fruit Juice", "FairyPotion",
})
SELF_DAMAGE_CARDS = frozenset({"Offering", "Hemokinesis", "Bloodletting", "Brutality", "Combust"})
META_SCALING_FINISHERS = frozenset({"Feed", "LessonLearned", "HandOfGreed", "RitualDagger"})

# Rough base values when live card metadata lacks explicit damage/block fields.
KNOWN_BLOCK = {
    "Defend_R": 5, "Defend_G": 5, "Defend_B": 5, "Defend_P": 5,
    "Shrug It Off": 8, "Iron Wave": 5, "True Grit": 7, "Ghostly Armor": 10,
    "Flame Barrier": 12, "Power Through": 15, "Impervious": 30, "Armaments": 5,
    "Sentinel": 5, "Second Wind": 10, "Entrench": 12, "PanicButton": 30,
    "Survivor": 8, "Backflip": 5, "Blur": 5, "Cloak And Dagger": 6, "Dash": 10,
    "Deflect": 4, "Dodge and Roll": 4, "Leg Sweep": 11, "PiercingWail": 8,
    "Glacier": 7, "Leap": 9, "Auto Shields": 11, "BootSequence": 10, "Charge Battery": 7,
    "Conserve Battery": 7, "Coolheaded": 4, "Reinforced Body": 14, "Genetic Algorithm": 12,
    "Vigilance": 8, "EmptyBody": 7, "Halt": 9, "Protect": 12, "Sanctity": 6,
    "ThirdEye": 7, "DeceiveReality": 4, "SpiritShield": 15, "Wallop": 9, "Prostrate": 4,
}
KNOWN_DAMAGE = {
    "Strike_R": 6, "Strike_G": 6, "Strike_B": 6, "Strike_P": 6,
    "Bash": 8, "Anger": 6, "Cleave": 8, "Clothesline": 12, "Headbutt": 9, "Heavy Blade": 14,
    "Iron Wave": 5, "Perfected Strike": 12, "Pommel Strike": 9, "Sword Boomerang": 9,
    "Thunderclap": 4, "Twin Strike": 10, "Wild Strike": 12, "Blood for Blood": 18,
    "Carnage": 20, "Dropkick": 5, "Hemokinesis": 15, "Pummel": 8, "Rampage": 8,
    "Reckless Charge": 7, "Sever Soul": 16, "Uppercut": 13, "Whirlwind": 15,
    "Bludgeon": 32, "Feed": 10, "Fiend Fire": 28, "Immolate": 21, "Reaper": 4, "Body Slam": 10,
    "Neutralize": 3, "Backstab": 11, "Bane": 7, "Dagger Spray": 8, "Dagger Throw": 9,
    "Flying Knee": 8, "Poisoned Stab": 6, "Quick Slash": 8, "Slice": 6, "Sucker Punch": 7,
    "All Out Attack": 10, "Dash": 10, "Eviscerate": 21, "Finisher": 12, "Masterful Stab": 12,
    "Predator": 15, "Riddle With Holes": 15, "Skewer": 14, "Die Die Die": 13, "Glass Knife": 16,
    "Ball Lightning": 7, "Barrage": 12, "Beam Cell": 3, "Gash": 3, "Cold Snap": 6,
    "Compile Driver": 7, "Go for the Eyes": 3, "Rebound": 9, "Streamline": 15, "Sweeping Beam": 6,
    "Doom and Gloom": 10, "FTL": 5, "Melter": 10, "Rip and Tear": 14, "Scrape": 7,
    "Sunder": 24, "All For One": 10, "Core Surge": 11, "Hyperbeam": 26, "Meteor Strike": 24,
    "Eruption": 9, "BowlingBash": 14, "CarveReality": 6, "Consecrate": 5, "CrushJoints": 8,
    "CutThroughFate": 7, "EmptyFist": 9, "FearNoEvil": 8, "FlurryOfBlows": 4, "FollowUp": 7,
    "FlyingSleeves": 8, "JustLucky": 3, "SashWhip": 8, "Tantrum": 9, "Wallop": 9,
    "WheelKick": 15, "Conclude": 12, "ReachHeaven": 10, "Ragnarok": 25, "LessonLearned": 10,
    "SandsOfTime": 20, "SignatureMove": 30, "WindmillStrike": 10, "TalkToTheHand": 5,
}


def _power_amount(entity, *names):
    for p in entity.get("powers") or ():
        pid = p.get("id") or p.get("name")
        if pid in names:
            return int(p.get("amount", 1))
    return 0


def _live_monsters(combat):
    out = []
    for idx, m in enumerate(combat.get("monsters") or ()):
        if not m.get("is_gone") and not m.get("half_dead") and m.get("current_hp", 1) > 0:
            out.append((idx, m))
    return out


def _monster_attack_damage(monster):
    intent = str(monster.get("intent") or "")
    if not intent.startswith("ATTACK"):
        return 0
    dmg = monster.get("move_adjusted_damage", -1)
    hits = monster.get("move_hits", 1)
    if dmg is None or dmg < 0:
        return 0
    return max(0, int(dmg)) * max(1, int(hits))


def _total_incoming_damage(combat):
    player = combat.get("player") or {}
    if _power_amount(player, "Intangible", "IntangiblePlayer") > 0:
        return sum(max(1, int(m.get("move_hits", 1))) for _, m in _live_monsters(combat) if _monster_attack_damage(m) > 0)
    return sum(_monster_attack_damage(m) for _, m in _live_monsters(combat))


def _passive_end_of_turn_block(combat):
    player = combat.get("player") or {}
    passive = _power_amount(player, "Metallicize") + _power_amount(player, "Plated Armor")
    if _power_amount(player, "LikeWater") > 0 and str(player.get("stance", "")).casefold() == "calm":
        passive += _power_amount(player, "LikeWater")
    # Frost orbs passive block
    focus = _power_amount(player, "Focus")
    for orb in player.get("orbs") or ():
        if str(orb.get("id", "")).casefold() == "frost":
            passive += max(0, 2 + focus)
    return passive


def _estimate_card_damage(card, player, target_monster=None):
    cid = canonical_card_base(card.get("id", ""))
    upgrades = int(card.get("upgrades", 0))
    if cid == "Body Slam":
        base = int(player.get("block", 0))
    else:
        base = KNOWN_DAMAGE.get(cid, 7 if card.get("type") == "ATTACK" else 0)
        if base > 0 and upgrades > 0:
            base += 3 * upgrades
    if base <= 0:
        return 0.0
    strength = _power_amount(player, "Strength")
    hits = 3 if cid in {"Pummel", "Sword Boomerang", "Tantrum", "Riddle With Holes"} else (2 if cid in {"Twin Strike", "Glass Knife", "Rip and Tear", "FlyingSleeves"} else 1)
    if cid == "Heavy Blade":
        strength *= (5 if upgrades > 0 else 3)
    dmg = max(0.0, base + strength * hits)
    if str(player.get("stance", "")).casefold() == "wrath":
        dmg *= 2.0
    elif str(player.get("stance", "")).casefold() == "divinity":
        dmg *= 3.0
    if _power_amount(player, "Weakened", "Weak") > 0:
        dmg *= 0.75
    if target_monster is not None and _power_amount(target_monster, "Vulnerable") > 0:
        dmg *= 1.5
    return dmg


def _estimate_card_block(card, player):
    cid = canonical_card_base(card.get("id", ""))
    upgrades = int(card.get("upgrades", 0))
    base = KNOWN_BLOCK.get(cid, 0)
    if base <= 0:
        return 0.0
    if upgrades > 0:
        base += 3 * upgrades
    dex = _power_amount(player, "Dexterity")
    blk = max(0.0, base + dex)
    if _power_amount(player, "Frail") > 0:
        blk *= 0.75
    return blk


def _target_score(monster, card_id, est_damage):
    hp = int(monster.get("current_hp", 1))
    blk = int(monster.get("block", 0))
    ehp = hp + blk
    inc = _monster_attack_damage(monster)
    mid = str(monster.get("id") or "")
    score = 0.0
    # Killing an attacking enemy immediately saves all its incoming damage!
    if est_damage >= ehp:
        score += 25.0 + inc * 1.4
    elif inc > 0:
        score += 4.0 + min(12.0, inc * 0.35)
    # Focus lower effective HP to remove actions off the board faster.
    score += max(0.0, 6.0 - ehp / 25.0)
    # High-priority targets
    if mid in {"Dagger", "GremlinWizard", "Mystic", "SlaverRed", "BookOfStabbing", "SpireSpear", "Reptomancer", "Byrd"}:
        score += 4.5
    if card_id in {"Disarm", "Malaise", "Leg Sweep", "Neutralize", "Sucker Punch", "Go for the Eyes"}:
        hits = max(1, int(monster.get("move_hits", 1)))
        score += inc * 0.4 + (hits - 1) * 5.0
    if card_id == "Catalyst":
        poison = _power_amount(monster, "Poison")
        score += poison * 4.0
    if card_id in VULN_CARDS and _power_amount(monster, "Vulnerable") == 0:
        score += 3.5 + hp / 40.0
    if mid in {"Spiker", "CorruptHeart"} and _power_amount(monster, "Thorns") >= 3 and est_damage <= 8:
        score -= 4.0
    return score


BOSS_MONSTER_IDS = frozenset({
    "CorruptHeart", "SpireShield", "SpireSpear", "AwakenedOne", "TimeEater", "Donu", "Deca",
    "SlimeBoss", "Hexaghost", "TheGuardian", "Champ", "TheCollector", "BronzeAutomaton",
})

DANGEROUS_ELITE_IDS = frozenset({
    "BookOfStabbing", "Reptomancer", "GremlinLeader", "Nemesis", "GiantHead", "Taskmaster",
})


def _effective_card_cost(card, has_corruption):
    if card.get("free_to_play_once") or (has_corruption and card.get("type") == "SKILL"):
        return 0
    return max(0, int(card.get("cost", 1)))


def _estimate_hand_playable_block(hand, player, energy, has_corruption):
    """Estimate maximum block playable from current hand within available energy (greedy by block/cost)."""
    candidates = []
    for c in hand:
        if not c.get("is_playable") or c.get("type") == "CURSE":
            continue
        blk = _estimate_card_block(c, player)
        if blk <= 0:
            continue
        cost = _effective_card_cost(c, has_corruption)
        if cost <= energy:
            candidates.append((blk / max(0.5, cost), cost, blk))
    candidates.sort(key=lambda x: (-x[0], x[1]))
    rem = energy
    total = 0.0
    for _, cost, blk in candidates:
        if cost <= rem:
            rem -= cost
            total += blk
    return total


def _has_multi_card_lethal(hand, player, monsters, energy, has_corruption):
    """Return True if playable attacks in hand within current energy can finish ALL remaining enemies."""
    if not monsters or len(monsters) > 2:
        return False
    total_ehp = sum(int(m.get("current_hp", 1)) + int(m.get("block", 0)) for _, m in monsters)
    target_ref = monsters[0][1] if len(monsters) == 1 else None
    attacks = []
    for c in hand:
        if not c.get("is_playable") or c.get("type") != "ATTACK":
            continue
        cost = _effective_card_cost(c, has_corruption)
        if cost > energy:
            continue
        dmg = _estimate_card_damage(c, player, target_ref)
        if c.get("id") in AOE_CARDS and len(monsters) == 2:
            dmg *= 2.0
        if dmg > 0:
            attacks.append((dmg / max(0.5, cost), cost, dmg))
    attacks.sort(key=lambda x: (-x[0], x[1]))
    rem = energy
    total_dmg = 0.0
    for _, cost, dmg in attacks:
        if cost <= rem:
            rem -= cost
            total_dmg += dmg
    return total_dmg >= total_ehp


def should_escalate_to_solver(state):
    """Decide whether the current combat state is complex/high-stakes enough to invoke the solver.

    Returns `(escalate: bool, reason: str | None)`. Follows SL single-combat principles:
    keep fights solver-free when local play achieves 0/minimal HP loss with 0 potions,
    and escalate whenever significant avoidable HP loss or potion usage is at stake.
    """
    combat = state.get("combat") or {}
    player = combat.get("player") or {}
    hand = combat.get("hand") or []
    monsters = _live_monsters(combat)
    if not monsters:
        return False, None

    floor = int(state.get("floor", 0))
    act = int(state.get("act", 1))
    room_type = str(state.get("room_type") or "")
    relic_names = {canonical_relic_id(r.get("id")) for r in (state.get("relics") or ()) if isinstance(r, dict)}
    monster_ids = {str(m.get("id") or "") for _, m in monsters}

    if state.get("screen_type") == "CARD_REWARD" and "Toolbox" in relic_names and int(combat.get("turn", 1)) == 1:
        return True, "toolbox_open"

    if act == 4 or floor in {16, 33, 50, 51, 55, 56} or room_type == "MonsterRoomBoss" or bool(monster_ids & BOSS_MONSTER_IDS):
        return True, "boss_or_act4"

    cur_hp = int(player.get("current_hp", state.get("current_hp", 50)))
    max_hp = max(1, int(player.get("max_hp", state.get("max_hp", 80))))
    hp_ratio = cur_hp / max(1, max_hp)
    cur_block = int(player.get("block", 0))
    energy = int(player.get("energy", 3))
    has_corruption = _power_amount(player, "Corruption") > 0
    incoming = _total_incoming_damage(combat)
    deficit = max(0, incoming - cur_block - _passive_end_of_turn_block(combat))
    hand_blk = _estimate_hand_playable_block(hand, player, energy, has_corruption)
    unblockable_deficit = max(0.0, deficit - hand_blk)

    if room_type == "MonsterRoomElite" or bool(monster_ids & DANGEROUS_ELITE_IDS):
        if act >= 2 or hp_ratio < 0.72 or deficit >= 18 or unblockable_deficit >= 10:
            return True, "dangerous_elite"

    if deficit >= cur_hp:
        return True, f"lethal_incoming({deficit}>={cur_hp})"
    if deficit >= max(24, int(cur_hp * 0.45)):
        return True, f"heavy_incoming({deficit})"
    # SL HP-loss guard: escalate when hand block alone cannot prevent >= 14 HP loss (unless we have lethal!).
    if unblockable_deficit >= 14 and not _has_multi_card_lethal(hand, player, monsters, energy, has_corruption):
        return True, f"unblockable_hp_loss({int(unblockable_deficit)})"

    playable = [c for c in hand if c.get("is_playable")]
    if len(hand) >= 8 and len(playable) >= 5:
        return True, "large_hand_combo"
    if ("Dead Branch" in relic_names and has_corruption) and len(playable) >= 3:
        return True, "branch_corruption_combo"
    if (_power_amount(player, "Confused") > 0 or "Snecko Eye" in relic_names) and len(playable) >= 5 and incoming >= 15:
        return True, "snecko_complex"
    if len(monsters) >= 3 and incoming >= 18:
        return True, "multi_enemy_pressure"

    return False, None


def _is_boss_or_act4(state, combat):
    room = str(state.get("room_type") or "")
    if room == "MonsterRoomBoss":
        return True
    if state.get("act", 1) == 4 or state.get("floor", 0) in {16, 33, 50, 51, 55, 56}:
        return True
    for _, m in _live_monsters(combat):
        if str(m.get("id") or "") in BOSS_MONSTER_IDS:
            return True
    return False


def _is_major_fight(state, combat):
    room = str(state.get("room_type") or "")
    if room in {"MonsterRoomBoss", "MonsterRoomElite"}:
        return True
    return _is_boss_or_act4(state, combat)


def choose_combat_action(state, combat_net=None):
    """Choose a legal in-combat action directly without requiring an external solver.

    Supports both `NONE` (normal combat: play_card / use_potion / end_turn) and in-combat
    selection screens (`HAND_SELECT`, `GRID`, `CARD_REWARD`).
    """
    if not state.get("ready_for_command"):
        return None
    screen = state.get("screen_type", "NONE")
    if screen in {"HAND_SELECT", "GRID", "CARD_REWARD"}:
        choice = combat_selection_action(state)
        return (choice, "combat_local") if choice is not None else None

    actions = state.get("actions") or []
    if not actions:
        return None

    # Optional neural CombatNet hook (for trained Ironclad neural combat model).
    if combat_net is not None:
        neural_choice = combat_net.choose(state, actions)
        if neural_choice is not None:
            return neural_choice, "combat_rl"

    combat = state.get("combat") or {}
    player = combat.get("player") or {}
    hand = combat.get("hand") or []
    monsters = _live_monsters(combat)
    if not monsters:
        end = next((a for a in actions if a["action"] == "end_turn"), None)
        return ({**end, "token": "end_turn"}, "combat_local") if end else None

    turn = int(combat.get("turn", 1))
    energy = int(player.get("energy", 0))
    cur_hp = int(player.get("current_hp", state.get("current_hp", 50)))
    max_hp = max(1, int(player.get("max_hp", state.get("max_hp", 80))))
    cur_block = int(player.get("block", 0))
    passive_blk = _passive_end_of_turn_block(combat)
    incoming = _total_incoming_damage(combat)
    deficit = max(0, incoming - cur_block - passive_blk)
    stance = str(player.get("stance", "")).casefold()
    has_barricade = _power_amount(player, "Barricade") > 0 or _power_amount(player, "Blur") > 0
    has_corruption = _power_amount(player, "Corruption") > 0
    has_fnp = _power_amount(player, "Feel No Pain") > 0
    has_de = _power_amount(player, "Dark Embrace") > 0
    has_artifact = _power_amount(player, "Artifact") > 0
    is_boss_or_act4 = _is_boss_or_act4(state, combat)
    is_major = _is_major_fight(state, combat)
    is_heart = any(str(m.get("id") or "") == "CorruptHeart" for _, m in monsters)
    awakened_p1 = any(str(m.get("id") or "") == "AwakenedOne" and _power_amount(m, "Curiosity") > 0 for _, m in monsters)
    gremlin_nob_alive = any(str(m.get("id") or "") == "GremlinNob" for _, m in monsters)
    beat_of_death = sum(_power_amount(m, "BeatOfDeath", "Beat of Death") for _, m in monsters)
    hand_playable_blk = _estimate_hand_playable_block(hand, player, energy, has_corruption)
    unblockable_deficit = max(0.0, deficit - hand_playable_blk)
    has_full_lethal = _has_multi_card_lethal(hand, player, monsters, energy, has_corruption)
    total_monster_ehp = sum(int(m.get("current_hp", 1)) + int(m.get("block", 0)) for _, m in monsters)

    hand_ids = {canonical_card_base(c.get("id")) for c in hand if c.get("is_playable")}
    has_exit_in_hand = bool(hand_ids & WRATH_EXIT)
    has_core_surge = "Core Surge" in hand_ids
    has_poison_on_board = any(_power_amount(m, "Poison") > 0 for _, m in monsters)

    best_score = -1e9
    best_choice = None

    for action in actions:
        kind = action["action"]
        if kind == "end_turn":
            # Baseline score for ending turn; cards/potions must beat 0.0 to be played.
            end_val = 0.0
            if stance == "wrath" and deficit > 0:
                end_val -= min(30.0, deficit * 0.6)
            if end_val > best_score:
                best_score = end_val
                best_choice = {"action": "end_turn", "token": "end_turn"}
            continue

        if kind == "use_potion":
            p_idx = action["index"]
            potions = state.get("potions") or []
            if not 0 <= p_idx < len(potions):
                continue
            pid = potions[p_idx].get("id", "")
            if pid == "FairyPotion":
                continue
            # SL consumable conservation:
            # - Against The Heart: zero residual value, use freely.
            # - Otherwise NEVER burn a potion if hand cards already yield lethal or full block!
            # - Save premium Heart potions unless facing lethal or massive unpreventable HP loss.
            if not is_heart and has_full_lethal:
                continue
            is_premium = pid in PREMIUM_HEART_POTIONS
            low_hp = cur_hp <= max(20, int(max_hp * 0.45))
            want_drink = False
            pot_score = -5.0
            if is_heart:
                want_drink = True
                pot_score = 14.0 + DEFENSIVE_POTIONS.get(pid, OFFENSIVE_BOSS_POTIONS.get(pid, 4.0))
            elif unblockable_deficit >= cur_hp:
                # Lethal rescue: drinking saves the run!
                want_drink = True
                pot_score = 30.0 + DEFENSIVE_POTIONS.get(pid, OFFENSIVE_BOSS_POTIONS.get(pid, 5.0))
            elif pid in DEFENSIVE_POTIONS:
                hp_threshold = 26 if is_premium else 18
                if low_hp:
                    hp_threshold = 18 if is_premium else 12
                if unblockable_deficit >= hp_threshold:
                    want_drink = True
                    pot_score = 10.0 + DEFENSIVE_POTIONS[pid] + (unblockable_deficit - hp_threshold) * 0.35
            elif pid in OFFENSIVE_BOSS_POTIONS and is_boss_or_act4 and turn <= 3:
                # Only spend offensive scaling potions early in Act 2+ Boss / Act 4 (or low-HP Act 1 Boss).
                if state.get("act", 1) >= 2 or cur_hp < int(max_hp * 0.78):
                    want_drink = True
                    pot_score = (6.5 if is_premium else 8.5) + OFFENSIVE_BOSS_POTIONS[pid] * 0.6
            if not want_drink:
                continue
            targets = action.get("target_indices") or [None]
            for tgt in targets:
                t_bonus = 0.0
                if tgt is not None:
                    monster = combat["monsters"][tgt]
                    t_bonus = _target_score(monster, pid, 20.0 if pid == "Fire Potion" else 0.0) * 0.2
                if pot_score + t_bonus > best_score:
                    best_score = pot_score + t_bonus
                    best_choice = {"action": "use_potion", "index": p_idx, "token": f"potion:{pid}"}
                    if tgt is not None:
                        best_choice["target"] = tgt
            continue

        if kind != "play_card":
            continue
        c_idx = action["index"]
        if not 0 <= c_idx < len(hand):
            continue
        card = hand[c_idx]
        cid = canonical_card_base(card.get("id", ""))
        ctype = card.get("type", "")
        cost = int(card.get("cost", 1))
        if card.get("free_to_play_once") or (has_corruption and ctype == "SKILL"):
            eff_cost = 0
        else:
            eff_cost = max(0, cost)

        # Skip curses / unplayable / Burn unless exhausting or harmless
        if ctype == "CURSE":
            continue

        targets = action.get("target_indices") or [None]
        for tgt in targets:
            target_monster = combat["monsters"][tgt] if tgt is not None else (monsters[0][1] if monsters else None)
            est_dmg = _estimate_card_damage(card, player, target_monster)
            est_blk = _estimate_card_block(card, player)
            score = 0.0

            # 1) Guaranteed lethal check (killing last enemy wins immediately with 0 damage taken!)
            if len(monsters) == 1 and target_monster is not None:
                ehp = int(target_monster.get("current_hp", 1)) + int(target_monster.get("block", 0))
                if est_dmg >= ehp:
                    score += 100.0
            elif cid in AOE_CARDS and est_dmg > 0:
                if all(est_dmg >= int(m.get("current_hp", 1)) + int(m.get("block", 0)) for _, m in monsters):
                    score += 100.0
            elif has_full_lethal and est_dmg > 0:
                # Multi-card lethal in hand: finish the fight cleanly to take 0 HP loss!
                score += 45.0

            # 1b) Permanent meta-scaling / free resource generation (Venomology/Alchemize, Genetic Algorithm, Feed, Lesson Learned, Hand of Greed)
            if cid == "Venomology":
                score += 14.0  # Generates a free potion (huge SL resource gain!)
            if cid == "Genetic Algorithm":
                score += 9.0   # Permanently grows future block
            if cid in UTILITY_SKILLS and cid != "Venomology":
                u_val = UTILITY_SKILLS[cid]
                # Dualcast / Multi-Cast only shine when at least one orb is channeled!
                if cid in {"Dualcast", "Multi-Cast"} and not (player.get("orbs") or ()):
                    u_val = -2.0
                score += u_val
            if cid in META_SCALING_FINISHERS and target_monster is not None:
                ehp = int(target_monster.get("current_hp", 1)) + int(target_monster.get("block", 0))
                if est_dmg >= ehp:
                    score += 24.0
            if cid in SELF_DAMAGE_CARDS:
                # SL HP preservation: avoid spending HP on Offering/Hemokinesis/Bloodletting when fight is nearly over or HP is low.
                if total_monster_ehp <= 16 or cur_hp <= 14:
                    score -= 10.0
                elif not is_major and deficit == 0:
                    score -= 3.0

            # 2) Setup Powers
            if cid in SETUP_POWERS:
                p_val = SETUP_POWERS[cid]
                if awakened_p1 and p_val < 8.0:
                    p_val -= 6.0  # Don't buff Awakened One with weak powers!
                if cid == "Biased Cognition" and has_core_surge and not has_artifact:
                    p_val -= 4.0  # Play Core Surge FIRST!
                if cid == "Biased Cognition" and has_artifact:
                    p_val += 4.0
                if cid == "Wraith Form v2" and deficit == 0 and turn == 1 and is_major:
                    p_val -= 2.5
                # Don't play expensive power if doing so leaves lethal incoming damage unblocked.
                if deficit >= cur_hp and eff_cost > 0 and est_blk == 0:
                    p_val -= 15.0
                score += p_val

            # 3) Core Surge before Biased Cognition
            if cid == "Core Surge" and "Biased Cognition" in hand_ids and not has_artifact:
                score += 11.0

            # 4) Energy & Draw early in turn
            if cid in ENERGY_AND_DRAW:
                score += 6.5 if eff_cost == 0 else 4.2
                if cid == "Battle Trance" and (hand_ids & {"Offering", "Acrobatics", "Pommel Strike", "Shrug It Off"}):
                    score -= 2.5  # Play other draw before Battle Trance's no-draw lock.
                if cid == "Offering" and cur_hp <= 10:
                    score -= 10.0

            # 5) Debuffs before attacks/block
            if cid in WEAK_AND_MITIGATION:
                if incoming > 0:
                    score += 7.0 + min(6.0, incoming * 0.15)
                else:
                    score += 2.5
            if cid in VULN_CARDS:
                score += 5.5 if any(c.get("type") == "ATTACK" and c.get("id") != cid and c.get("is_playable") for c in hand) else 2.5

            # 6) SL Minimum-HP-loss Block valuation vs incoming damage
            if est_blk > 0:
                useful_blk = min(est_blk, float(deficit))
                if deficit > 0 and not has_full_lethal:
                    # Strictly prioritize preventing avoidable HP loss over non-lethal chip attacks!
                    urgency = 3.2 if deficit >= cur_hp else (2.1 if deficit >= cur_hp * 0.35 else 1.55)
                    blk_score = useful_blk * urgency + 3.0
                    # Gremlin Nob punishes Skills with +2/+3 Strength — only block big hits against Nob.
                    if gremlin_nob_alive and ctype == "SKILL" and deficit < cur_hp and useful_blk < 10:
                        blk_score -= 9.0
                    score += blk_score
                elif has_barricade or "Body Slam" in hand_ids:
                    score += est_blk * 0.45 + 1.5
                elif has_corruption and ctype == "SKILL":
                    score += 1.5 if (has_fnp or has_de) else 0.3
                else:
                    # No incoming damage and no Barricade — don't waste energy over-blocking.
                    score -= 1.5 if eff_cost > 0 else 0.0

            # 7) Damage & AoE valuation
            if est_dmg > 0:
                # When facing unblocked damage without lethal, value attacks lower than preventing HP loss
                # EXCEPT when an attack directly kills an attacking enemy (removing its damage!).
                kills_attacker = (
                    target_monster is not None
                    and _monster_attack_damage(target_monster) > 0
                    and est_dmg >= int(target_monster.get("current_hp", 1)) + int(target_monster.get("block", 0))
                )
                dmg_mult = 0.42 if (deficit == 0 or has_full_lethal or kills_attacker) else 0.24
                if cid in AOE_CARDS and len(monsters) >= 2:
                    score += est_dmg * len(monsters) * dmg_mult + 3.0
                else:
                    score += est_dmg * dmg_mult + 1.5
                if kills_attacker:
                    # Killing an attacking enemy saves ALL its incoming damage — worth at least as much as blocking it!
                    saved = _monster_attack_damage(target_monster)
                    score += saved * 1.7 + 4.0
                if target_monster is not None:
                    score += _target_score(target_monster, cid, est_dmg) * 0.25

            # 8) Archetype-specific tactics
            if cid == "Catalyst":
                if has_poison_on_board:
                    score += 10.0
                else:
                    score -= 8.0
            if cid in POISON_APPLIERS and "Catalyst" in hand_ids:
                score += 4.5  # Apply poison BEFORE Catalyst!
            if cid == "Armaments":
                unupgraded = sum(1 for c in hand if c.get("upgrades", 0) == 0 and c.get("id") != "Armaments")
                score += min(6.0, unupgraded * 1.2)
            if cid == "Reaper" and cur_hp < max_hp - 8:
                score += 5.0
            if cid == "Feed" and target_monster is not None:
                ehp = int(target_monster.get("current_hp", 1)) + int(target_monster.get("block", 0))
                if est_dmg >= ehp:
                    score += 18.0
            if has_corruption and ctype == "SKILL" and (has_fnp or has_de):
                score += 3.5

            # 9) Watcher Wrath safety
            if cid in WRATH_ENTRY and stance != "wrath":
                if incoming > 0 and not has_exit_in_hand and incoming * 2 >= cur_hp:
                    score -= 25.0  # Never suicide into Wrath!
                elif incoming > 0 and not has_exit_in_hand and incoming * 2 > cur_block + 15:
                    score -= 8.0
                else:
                    score += 4.5
            if cid in WRATH_EXIT and stance == "wrath" and deficit > 0:
                score += 14.0 + deficit * 0.5
            if cid in END_OF_TURN_CARDS:
                # Play Vault / Conclude / Meditate near end of turn after spending other energy.
                other_playable = sum(1 for c in hand if c.get("is_playable") and c.get("id") not in END_OF_TURN_CARDS)
                score += (-4.0 if other_playable > 0 and energy > eff_cost else 6.0)

            # 10) Beat of Death tax on low-impact 0-block cards vs Heart
            if beat_of_death > 0 and est_blk == 0 and score < 5.0 and cur_block < beat_of_death:
                score -= beat_of_death * 1.5

            # Small efficiency tie-breaker for free cards
            if eff_cost == 0:
                score += 0.6

            if score > best_score:
                best_score = score
                best_choice = {"action": "play_card", "index": c_idx, "token": f"card:{cid}"}
                if tgt is not None:
                    best_choice["target"] = tgt

    if best_choice is None:
        return None
    return best_choice, "combat_local"
