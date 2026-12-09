"""Canonical Slay the Spire 1 internal IDs for cards, relics, bosses, and starter setups.

CommunicationMod and `.run` telemetry files both use STS1's internal Java IDs
(e.g. `Venomology` for Alchemize, `Gash` for Claw, `Cables` for Gold-Plated Cables),
while Act 2 boss strings differ between `.run` files (`Champ`, `Collector`, `Automaton`)
and live CommunicationMod (`The Champ`, `The Collector`, `Bronze Automaton`).
"""

STARTER_DECKS = {
    "IRONCLAD": {"Strike_R": 5, "Defend_R": 4, "Bash": 1},
    "THE_SILENT": {"Strike_G": 5, "Defend_G": 5, "Neutralize": 1, "Survivor": 1},
    "DEFECT": {"Strike_B": 4, "Defend_B": 4, "Zap": 1, "Dualcast": 1},
    "WATCHER": {"Strike_P": 4, "Defend_P": 4, "Eruption": 1, "Vigilance": 1},
}

STARTER_RELICS = {
    "IRONCLAD": "Burning Blood",
    "THE_SILENT": "Ring of the Snake",
    "DEFECT": "Cracked Core",
    "WATCHER": "PureWater",
}

STARTER_RELIC_UPGRADES = {
    "Black Blood": "Burning Blood",
    "Ring of the Serpent": "Ring of the Snake",
    "FrozenCore": "Cracked Core",
    "HolyWater": "PureWater",
}

VALID_CHARACTERS = frozenset(STARTER_DECKS)
CHARACTER_ORDER = ("IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER")

# Map common display names / legacy aliases -> true STS1 internal card IDs.
CARD_ID_ALIASES = {
    "Alchemize": "Venomology",
    "Sneaky Strike": "Underhanded Strike",
    "Claw": "Gash",
    "Overclock": "Steam Power",
    "Foresight": "Wireheading",
    "Tranquility": "ClearTheMind",
    "SimmeringFury": "Vengeance",
    "PressurePoints": "PathToVictory",
    "Rushdown": "Adaptation",
    "MasterOfStrategy": "Master of Strategy",
    "Nightmare": "Night Terror",
    "Wraith Form": "Wraith Form v2",
    "Fasting": "Fasting2",
}

# Map common display names / legacy aliases -> true STS1 internal relic IDs.
RELIC_ID_ALIASES = {
    "GoldPlatedCables": "Cables",
    "Gold-Plated Cables": "Cables",
    "Snecko Skull": "Snake Skull",
    "Sacred Bark": "SacredBark",
    "Orange Pellets": "OrangePellets",
    "Clockwork Souvenir": "ClockworkSouvenir",
    "Tungsten Rod": "TungstenRod",
    "Fossilized Helix": "FossilizedHelix",
    "Duality": "Yang",
    "Meal Ticket": "MealTicket",
    "Horn Cleat": "HornCleat",
    "Captain's Wheel": "CaptainsWheel",
    "The Abacus": "TheAbacus",
    "Dolly's Mirror": "DollysMirror",
    "Self-Forming Clay": "Self Forming Clay",
}

# Unify `.run` Act 2 / Act 4 boss names with CommunicationMod live names.
BOSS_ID_ALIASES = {
    "Champ": "The Champ",
    "Collector": "The Collector",
    "Automaton": "Bronze Automaton",
    "The Heart": "Corrupt Heart",
}

# Known card base energy costs (0, 2, 3, or -1 for X-cost; unlisted cards default to 1).
ZERO_COST_CARDS = frozenset({
    # Ironclad
    "Anger", "Bloodletting", "Clash", "Flex", "Havoc", "Intimidate", "Rage", "Reckless Charge",
    "Seeing Red", "Warcry",
    # Silent
    "Adrenaline", "Backstab", "Bullet Time", "Calculated Gamble", "Deflect", "Distraction",
    "Endless Agony", "Escape Plan", "Finisher", "Grand Finale", "Masterful Stab", "Neutralize",
    "Prepared", "Reflex", "Setup", "Slice", "Tactician",
    # Defect
    "Aggregate", "Beam Cell", "BootSequence", "Chill", "Gash", "Double Energy", "FTL",
    "Go for the Eyes", "Overclock", "Steam Power", "Steam", "Turbo", "White Noise", "Zap",
    "Fission", "Seek", "Reboot",
    # Watcher
    "Alpha", "ClearTheMind", "Consecrate", "Crescendo", "FlurryOfBlows", "Halt", "JustLucky",
    "Miracle", "Prostrate", "Scrawl", "Weave",
    # Colorless
    "Blind", "Dark Shackles", "Deep Breath", "Dramatic Entrance", "Finesse", "Flash of Steel",
    "Good Instincts", "Impatience", "Jack Of All Trades", "Madness", "Master of Strategy",
    "PanicButton", "Panacea", "Purity", "Sadistic Nature", "Secret Technique", "Secret Weapon",
    "Swift Strike", "Thinking Ahead", "Trip",
})

HIGH_COST_CARDS = frozenset({
    # 2+ cost Ironclad
    "Barricade", "Bash", "Bludgeon", "Carnage", "Clothesline", "Corruption", "Dark Embrace",
    "Demon Form", "Entrench", "Fiend Fire", "Flame Barrier", "Heavy Blade", "Immolate",
    "Impervious", "Juggernaut", "Perfected Strike", "Power Through", "Sentinel", "Sever Soul",
    "Shockwave", "Uppercut",
    # 2+ cost Silent
    "Bouncing Flask", "Bullet Time", "Choke", "Corpse Explosion", "Crippling Poison", "Dash",
    "Envenom", "Eviscerate", "Leg Sweep", "Night Terror", "Predator", "Riddle With Holes",
    "Underhanded Strike", "Wraith Form v2",
    # 2+ cost Defect
    "All For One", "Buffer", "Consume", "Creative AI", "Doom and Gloom", "Echo Form",
    "Electrodynamics", "Force Field", "Fusion", "Glacier", "Hyperbeam", "Meteor Strike",
    "Rainbow", "Sunder", "Thunder Strike",
    # 2+ cost Watcher
    "DeceiveReality", "DevaForm", "Eruption", "Fasting2", "Omniscience", "Protect", "Ragnarok",
    "ReachHeaven", "SandsOfTime", "SignatureMove", "SpiritShield", "Swivel", "Vault",
    "Vigilance", "Wallop", "WheelKick", "WindmillStrike", "Worship",
    # 2+ cost Colorless
    "Apotheosis", "HandOfGreed", "Mayhem", "The Bomb",
})

X_COST_CARDS = frozenset({
    "Whirlwind", "Doppelganger", "Malaise", "Skewer", "Multi-Cast", "Reinforced Body",
    "Tempest", "Collect", "ConjureBlade", "Transmutation",
})


def canonical_card_base(card_id):
    """Strip any `+` upgrade suffix and map legacy/display card names to true STS1 internal IDs."""
    if not card_id:
        return ""
    base = str(card_id).partition("+")[0]
    return CARD_ID_ALIASES.get(base, base)


def canonical_card_id(card_id):
    """Canonicalize a card ID while preserving any `+` upgrade suffix (e.g. `Alchemize+` -> `Venomology+`)."""
    if not card_id:
        return ""
    raw = str(card_id)
    base, plus, suffix = raw.partition("+")
    canon = CARD_ID_ALIASES.get(base, base)
    return f"{canon}+{suffix}" if plus else canon


def canonical_relic_id(relic_id):
    """Map legacy/display relic names to true STS1 internal relic IDs."""
    if not relic_id:
        return ""
    raw = str(relic_id)
    return RELIC_ID_ALIASES.get(raw, raw)


def canonical_boss_id(boss_name):
    """Normalize Act 1-4 boss strings across `.run` files and live CommunicationMod."""
    if not boss_name:
        return None
    raw = str(boss_name)
    return BOSS_ID_ALIASES.get(raw, raw)


def card_cost_band(card_id):
    """Return 'zero', 'one', 'high', or 'x' for a card ID (used for Snecko / 4+ energy interaction features)."""
    base = canonical_card_base(card_id)
    if base in X_COST_CARDS:
        return "x"
    if base in HIGH_COST_CARDS:
        return "high"
    if base in ZERO_COST_CARDS:
        return "zero"
    return "one"
