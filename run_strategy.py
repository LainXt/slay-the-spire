"""Contextual route, deckbuilding, shop, upgrade, and relic policy for STS1."""

from collections import Counter


# Original game's stable IDs. Scores use roles; the same card can fill several needs.
ROLE_CARDS = {
    "damage": set(
        "Anger|Blood for Blood|Bludgeon|Body Slam|Carnage|Clothesline|Dropkick|Feed|Fiend Fire|"
        "Headbutt|Heavy Blade|Hemokinesis|Immolate|Iron Wave|Perfected Strike|Pommel Strike|Pummel|"
        "Rampage|Reaper|Reckless Charge|Sever Soul|Sword Boomerang|Twin Strike|Uppercut|Whirlwind|Wild Strike|"
        "Backstab|Blade Dance|Dagger Throw|Dash|Eviscerate|Flying Knee|Glass Knife|Masterful Stab|"
        "Poisoned Stab|Predator|Quick Slash|Skewer|Sucker Punch|Underhanded Strike|"
        "Ball Lightning|Beam Cell|Cold Snap|Compile Driver|Doom and Gloom|FTL|Go for the Eyes|"
        "Melter|Meteor Strike|Rip and Tear|Streamline|Sunder|"
        "BowlingBash|CarveReality|CutThroughFate|EmptyFist|FearNoEvil|FlurryOfBlows|ReachHeaven|"
        "SashWhip|Tantrum|Wallop|WheelKick".split("|")
    ),
    "block": set(
        "Armaments|Barricade|Disarm|Entrench|Feel No Pain|Flame Barrier|Ghostly Armor|Impervious|"
        "Intimidate|Metallicize|Power Through|Rage|Second Wind|Shockwave|Shrug It Off|True Grit|"
        "After Image|Backflip|Blur|Cloak And Dagger|Dash|Deflect|Dodge and Roll|Footwork|"
        "Leg Sweep|Malaise|PiercingWail|Wraith Form v2|"
        "Auto Shields|BootSequence|Buffer|Chill|Conserve Battery|Coolheaded|Genetic Algorithm|"
        "Glacier|Leap|Reinforced Body|Self Repair|"
        "DeceiveReality|EmptyBody|Halt|MentalFortress|Protect|Sanctity|SpiritShield|TalkToTheHand|"
        "ThirdEye|Wallop".split("|")
    ),
    "area": set(
        "Cleave|Combust|Immolate|Reaper|Shockwave|Thunderclap|Whirlwind|"
        "All Out Attack|Corpse Explosion|Crippling Poison|Dagger Spray|Die Die Die|"
        "Doom and Gloom|Electrodynamics|Hyperbeam|Sweeping Beam|"
        "BowlingBash|Conclude|Consecrate".split("|")
    ),
    "scaling": set(
        "Barricade|Corruption|Dark Embrace|Demon Form|Feel No Pain|Inflame|Juggernaut|Limit Break|"
        "Metallicize|Rupture|Spot Weakness|"
        "Accuracy|After Image|Catalyst|Envenom|Footwork|Night Terror|Noxious Fumes|Phantasmal Killer|"
        "Biased Cognition|Capacitor|Consume|Creative AI|Defragment|Echo Form|Loop|"
        "Adaptation|Devotion|Establishment|Fasting2|LikeWater|MentalFortress".split("|")
    ),
    "draw": set(
        "Battle Trance|Brutality|Burning Pact|Dark Embrace|Evolve|Offering|Pommel Strike|Shrug It Off|"
        "Acrobatics|Adrenaline|Backflip|Calculated Gamble|Predator|Prepared|Reflex|Tools of the Trade|"
        "Compile Driver|Coolheaded|Fission|Machine Learning|Reboot|Seek|Skim|"
        "Adaptation|CutThroughFate|EmptyMind|InnerPeace|Scrawl|WheelKick".split("|")
    ),
    "energy": set(
        "Bloodletting|Corruption|Offering|Seeing Red|Sentinel|"
        "Adrenaline|Concentrate|Outmaneuver|Tactician|"
        "Aggregate|Double Energy|Fusion|Meteor Strike|Plasma|Turbo|"
        "Calm|DevaForm|EmptyMind|FearNoEvil|InnerPeace|Meditate|Miracle|Vigilance".split("|")
    ),
    "status_clear": set(
        "Burning Pact|Evolve|Fiend Fire|Second Wind|Sever Soul|True Grit|"
        "Acrobatics|Calculated Gamble|Prepared|Survivor|"
        "Recycle|"
        "Scry|ThirdEye".split("|")
    ),
}

DEPENDENCIES = {
    "Catalyst": {"Deadly Poison", "Bouncing Flask", "Noxious Fumes", "Poisoned Stab", "Corpse Explosion", "Crippling Poison", "Envenom"},
    "Limit Break": {"Inflame", "Spot Weakness", "Demon Form", "Flex", "Rupture", "Vajra", "Girya", "Du-Vu Doll", "Shuriken", "Brimstone"},
    "Reflex": {"Acrobatics", "Prepared", "Calculated Gamble", "Dagger Throw", "Survivor"},
    "Accuracy": {"Blade Dance", "Cloak And Dagger", "Infinite Blades", "Storm of Steel"},
    "Consume": {"Capacitor", "Inserter", "Runic Capacitor"},
    "Barricade": {"Impervious", "Power Through", "Entrench", "Second Wind", "Feel No Pain", "Flame Barrier", "Corruption"},
    "Entrench": {"Barricade", "Impervious", "Power Through", "Second Wind", "Feel No Pain", "Corruption", "Calipers"},
    "Body Slam": {"Barricade", "Entrench", "Impervious", "Power Through", "Second Wind", "Feel No Pain", "Shrug It Off", "Flame Barrier"},
    "Heavy Blade": {"Inflame", "Spot Weakness", "Demon Form", "Flex", "Rupture", "Vajra", "Girya", "Shuriken", "Brimstone"},
    "Rupture": {"Bloodletting", "Offering", "Hemokinesis", "Combust", "Brutality", "Pain"},
    "Juggernaut": {"Feel No Pain", "Second Wind", "Power Through", "Barricade", "Rage", "Metallicize", "Corruption"},
}

LOW_VALUE = {
    "Clash", "Wild Strike", "Reckless Charge", "Searing Blow", "Fire Breathing", "Flex",
    "Concentrate", "Bane", "Riddle With Holes", "Distraction", "Heel Hook", "Reprogram",
    "Scrape", "Thunderclap", "Rampage", "Havoc", "Infernal Blade", "Warcry", "Berserk",
}

STRONG = {
    "Offering", "Corruption", "Impervious", "Fiend Fire", "Feed", "Reaper", "Shockwave",
    "Disarm", "Battle Trance", "Exhume", "Immolate", "Power Through", "Second Wind",
    "Apotheosis", "PanicButton", "MasterOfStrategy",
    "Die Die Die", "Adrenaline", "Wraith Form v2", "Malaise", "Corpse Explosion", "Well Laid Plans",
    "Glacier", "Seek", "Defragment", "Biased Cognition", "Electrodynamics", "Echo Form", "Core Surge",
    "Scrawl", "Vault", "Tantrum", "Adaptation", "MentalFortress", "InnerPeace", "Meditate",
}

# Cards whose upgrade changes cost, targeting, exhaust behavior, draw count, or AoE/debuff duration.
UPGRADE_TIERS = {
    # Tier 1: transformative upgrades
    "Apotheosis": 7.0,
    "True Grit": 6.5,
    "Armaments": 6.0,
    "Corruption": 6.0,
    "Dark Embrace": 6.0,
    "Limit Break": 6.0,
    "Shockwave": 5.8,
    "Uppercut": 5.8,
    "Offering": 5.6,
    "Feel No Pain": 5.5,
    "Fiend Fire": 5.5,
    "Immolate": 5.5,
    "Pommel Strike": 5.4,
    "Body Slam": 5.3,
    "Entrench": 5.2,
    "Barricade": 5.2,
    "Exhume": 5.2,
    "Wraith Form v2": 6.5,
    "Well Laid Plans": 6.0,
    "Neutralize": 5.5,
    "Defragment": 6.0,
    "Fission": 6.0,
    "Seek": 5.8,
    "Biased Cognition": 5.5,
    "Eruption": 6.5,
    "TalkToTheHand": 5.8,
    "Adaptation": 5.8,
    # Tier 2: high-value upgrades
    "Battle Trance": 4.8,
    "Burning Pact": 4.8,
    "Disarm": 4.8,
    "Inflame": 4.8,
    "Spot Weakness": 4.8,
    "Second Wind": 4.7,
    "Power Through": 4.6,
    "Flame Barrier": 4.6,
    "Bloodletting": 4.6,
    "Seeing Red": 4.6,
    "Whirlwind": 4.6,
    "Hemokinesis": 4.5,
    "Carnage": 4.5,
    "Bludgeon": 4.5,
    "Shrug It Off": 4.4,
    "Feed": 4.4,
    "Reaper": 4.4,
    "Evolve": 4.4,
    "Impervious": 4.3,
    "Demon Form": 4.3,
    "Anger": 4.2,
    "Ghostly Armor": 4.2,
    "Headbutt": 4.1,
    "Double Tap": 4.1,
    "Dual Wield": 4.1,
    "Metallicize": 4.0,
    "Combust": 4.0,
}

EXHAUST_SOURCES = {"True Grit", "Second Wind", "Burning Pact", "Fiend Fire", "Sever Soul", "Corruption"}
SELF_EXHAUST = {
    "Shockwave", "Disarm", "Impervious", "Offering", "Seeing Red", "Exhume",
    "Pummel", "Feed", "Reaper", "Intimidate", "Dark Shackles", "PanicButton", "Apotheosis",
}
STATUS_GENERATORS = {"Power Through", "Wild Strike", "Reckless Charge", "Immolate"}
STRENGTH_SOURCES = {"Inflame", "Spot Weakness", "Demon Form", "Limit Break", "Rupture", "Flex"}
STRENGTH_RELICS = {"Vajra", "Girya", "Du-Vu Doll", "Shuriken", "Brimstone", "Red Skull", "Sling", "MutagenicStrength"}
MULTI_HIT_ATTACKS = {"Pummel", "Sword Boomerang", "Twin Strike", "Whirlwind", "Heavy Blade", "Fiend Fire", "Reaper"}
SELF_DAMAGE_CARDS = {"Bloodletting", "Offering", "Hemokinesis", "Combust", "Brutality"}
ENERGY_RELICS = {
    "Coffee Dripper", "Fusion Hammer", "Cursed Key", "Runic Dome", "Ectoplasm",
    "Philosopher's Stone", "Mark of Pain", "Velvet Choker", "Sozu", "SlaversCollar",
    "Busted Crown", "HoveringKite", "Nuclear Battery", "HolyWater", "VioletLotus",
}
EXHAUST_RELICS = {"Dead Branch", "Charon's Ashes", "Feel No Pain"}

# Base shop relic valuations (compared against price / 100 in shop_score).
RELIC_SHOP_VALUE = {
    # S-tier / game-defining
    "Dead Branch": 5.5,
    "Mummified Hand": 4.8,
    "Incense Burner": 4.8,
    "Tungsten Rod": 4.8,
    "Torii": 4.6,
    "Gambling Chip": 4.6,
    "Fossilized Helix": 4.5,
    "Bag of Preparation": 4.4,
    "Pocketwatch": 4.4,
    "Membership Card": 4.4,
    "PreservedInsect": 4.3,
    "Medical Kit": 4.2,
    "Charon's Ashes": 4.2,
    "Self-Forming Clay": 4.1,
    "Orange Pellets": 4.1,
    "Clockwork Souvenir": 4.1,
    "Paper Frog": 4.0,
    "Horn Cleat": 4.0,
    "Captain's Wheel": 4.0,
    "Anchor": 3.9,
    "Shuriken": 3.9,
    "Kunai": 3.9,
    "Meat on the Bone": 3.9,
    "Pantograph": 3.8,
    "Thread and Needle": 3.8,
    "Ice Cream": 3.8,
    "Chemical X": 3.7,
    "Brimstone": 3.4,
    # A-tier solid value
    "Sling": 3.6,
    "Bronze Scales": 3.6,
    "Vajra": 3.5,
    "Oddly Smooth Stone": 3.5,
    "Lantern": 3.5,
    "Happy Flower": 3.5,
    "Centennial Puzzle": 3.5,
    "Centennial": 3.5,
    "Bag of Marbles": 3.5,
    "Red Skull": 3.5,
    "Orichalcum": 3.4,
    "Akabeko": 3.4,
    "Pen Nib": 3.4,
    "Gremlin Horn": 3.4,
    "Toolbox": 3.3,
    "Sundial": 3.3,
    "The Abacus": 3.3,
    "Omamori": 3.3,
    "Ornamental Fan": 3.3,
    "Eternal Feather": 3.3,
    "Regal Pillow": 3.2,
    "Toy Ornithopter": 3.2,
    "White Beast Statue": 3.2,
    "Potion Belt": 3.2,
    "The Courier": 3.2,
    "Orrery": 3.2,
    "Dolly's Mirror": 3.2,
    "Lee's Waffle": 3.0,
    "Art of War": 3.1,
    "Letter Opener": 3.0,
    "Mercury Hourglass": 3.0,
    "Nunchaku": 3.1,
    "Calipers": 3.0,
    "Magic Flower": 3.4,
    "Champion Belt": 3.6,
    "Runic Capacitor": 3.6,
    "DataDisk": 3.5,
    "GoldPlatedCables": 3.8,
    "Frozen Eye": 2.4,
    "Smiling Mask": 3.0,
    "Meal Ticket": 3.1,
    "Molten Egg 2": 3.8,
    "Toxic Egg 2": 4.2,
    "Frozen Egg 2": 3.8,
    "Singing Bowl": 3.1,
    "Prayer Wheel": 3.6,
    "Question Card": 3.5,
    "Ancient Tea Set": 3.1,
    "Art of War": 3.1,
    "Lizard Tail": 3.8,
}

POTION_SHOP_VALUE = {
    "FairyPotion": 2.6,
    "CultistPotion": 2.5,
    "GhostInAJar": 2.5,
    "DuplicationPotion": 2.2,
    "LiquidMemories": 2.2,
    "GamblersBrew": 2.1,
    "HeartOfIron": 2.0,
    "EssenceOfSteel": 2.0,
    "DistilledChaos": 1.9,
    "Strength Potion": 1.9,
    "Dexterity Potion": 1.9,
    "Fire Potion": 1.8,
    "Explosive Potion": 1.8,
    "Block Potion": 1.7,
    "Swift Potion": 1.7,
    "Energy Potion": 1.7,
    "Ancient Potion": 1.7,
    "LiquidBronze": 1.7,
    "FearPotion": 1.6,
    "Weak Potion": 1.6,
    "SpeedPotion": 1.6,
    "SteroidPotion": 1.6,
    "PowerPotion": 1.6,
    "AttackPotion": 1.5,
    "SkillPotion": 1.5,
    "ColorlessPotion": 1.4,
    "BlessingOfTheForge": 1.6,
    "Elixir": 1.4,
    "BloodPotion": 1.5,
    "Fruit Juice": 1.6,
    "EntropicBrew": 1.9,
    "SmokeBomb": 0.9,
}


def relic_ids(state):
    return {relic["id"] for relic in state.get("relics", ()) if isinstance(relic, dict) and relic.get("id")}


def base_energy(state):
    relics = relic_ids(state)
    return 3 + sum(1 for r in ENERGY_RELICS if r in relics)


def deck_cards_list(state):
    deck = state.get("decision", {}).get("context", {}).get("deck")
    if isinstance(deck, dict) and isinstance(deck.get("cards"), list):
        return deck["cards"]
    return []


def deck_counts(state):
    deck = state.get("decision", {}).get("context", {}).get("deck")
    if deck is None:
        return Counter(state.get("deck_card_ids", []))
    counts = Counter()
    for card in deck["cards"]:
        counts[card["id"]] += card.get("copies", 1)
    return counts


def role_counts(deck):
    return {role: sum(deck[card] for card in cards) for role, cards in ROLE_CARDS.items()}


def has_strength_scaling(deck, relics):
    return any(deck[c] for c in STRENGTH_SOURCES) or bool(relics & STRENGTH_RELICS)


def has_exhaust_engine(deck, relics):
    return (
        deck["Corruption"] > 0
        or sum(deck[c] for c in EXHAUST_SOURCES) >= 1
        or bool(relics & {"Dead Branch", "Charon's Ashes"})
    )


def grid_score(state, option):
    screen = state["screen_state"]
    if option["action"] in {"confirm", "proceed"} and screen.get("confirm_up"):
        return 5
    if option["action"] != "choose":
        return None
    cards = screen.get("cards", [])
    if not 0 <= option["index"] < len(cards):
        return None
    card = cards[option["index"]]
    card_id = card["id"]
    if screen.get("for_transform"):
        predicted = transform_value(state, card_id, card.get("upgrades", 0))
        if predicted is not None:
            return predicted
    if (state.get("room_type") == "EventRoom" and len(cards) == 20 and screen.get("num_cards") == 1
            and not any(screen.get(flag) for flag in ("for_upgrade", "for_purge", "for_transform"))):
        return card_value(state, card)
    if screen.get("for_upgrade"):
        if card_id in UPGRADE_TIERS:
            bonus = 0.0
            deck = deck_counts(state)
            # Upgrade synergies: Limit Break+ matters hugely when we already have strength.
            if card_id == "Limit Break" and not has_strength_scaling(deck, relic_ids(state)):
                bonus -= 2.5
            if card_id == "Body Slam" and deck["Barricade"] + deck["Entrench"] + deck["Impervious"] + deck["Power Through"] == 0:
                bonus -= 2.0
            if card_id == "True Grit" and (deck["Feel No Pain"] or deck["Dark Embrace"] or deck["Corruption"]):
                bonus += 0.6
            if card_id == "Dark Embrace" and (deck["Corruption"] or deck["Fiend Fire"] or deck["Second Wind"]):
                bonus += 0.8
            return UPGRADE_TIERS[card_id] + bonus
        if card_id == "Bash" and state.get("act", 1) == 1:
            return 4.0
        if card_id in STRONG or card_id in ROLE_CARDS["area"]:
            return 3.2
        return 0.5 if card.get("rarity") == "BASIC" else 2.0
    if screen.get("for_purge") or screen.get("for_transform"):
        if card.get("type") == "CURSE" and card_id not in {"AscendersBane", "CurseOfTheBell", "Necronomicurse"}:
            return 6.0
        deck = deck_counts(state)
        if card_id.startswith("Strike_"):
            # Keep Strikes slightly longer if Perfected Strike is carrying Act 1.
            penalty = 1.2 if deck["Perfected Strike"] > 0 and state.get("act", 1) == 1 else 0.0
            return 3.5 - penalty - card.get("upgrades", 0)
        if card_id.startswith("Defend_"):
            # With Corruption, Defend is a 0-cost exhaustable skill — prefer removing Strikes first.
            penalty = 0.7 if deck["Corruption"] > 0 else 0.0
            return 2.3 - penalty - card.get("upgrades", 0)
        if card_id in LOW_VALUE:
            return 1.8 - 0.5 * card.get("upgrades", 0)
        return 0.2
    relics = state.get("relics", [])
    if (state.get("room_type") in {"TreasureRoom", "TreasureRoomBoss"} and relics
            and screen.get("num_cards") == 1 and not screen.get("any_number")):
        last_relic = relics[-1]["id"]
        if last_relic == "Bottled Tornado" and all(c.get("type") == "POWER" for c in cards):
            return (
                4.0 if card_id in {"Corruption", "Dark Embrace", "Feel No Pain", "Electrodynamics",
                                   "Echo Form", "Footwork", "MentalFortress", "Evolve", "Inflame"}
                else 1.0
            ) + .25 * card.get("upgrades", 0)
        if last_relic == "Bottled Lightning" and all(c.get("type") == "SKILL" for c in cards):
            return (
                4.5 if card_id in {"Apotheosis", "Offering", "Battle Trance", "Shockwave", "Seek",
                                   "Adrenaline", "Scrawl", "Vault", "Seeing Red", "Bloodletting"}
                else 2.5 if card_id in ROLE_CARDS["draw"] or card_id in ROLE_CARDS["block"]
                else 0.5
            ) + .25 * card.get("upgrades", 0)
        if last_relic == "Bottled Flame" and all(c.get("type") == "ATTACK" for c in cards):
            return (
                4.2 if card_id in {"Immolate", "Whirlwind", "Uppercut", "Pommel Strike", "Carnage",
                                   "Backstab", "Die Die Die", "Core Surge", "Tantrum"}
                else 2.0 if card_id in ROLE_CARDS["damage"]
                else 0.5
            ) + .25 * card.get("upgrades", 0)
    return None


def transform_value(state, card_id, upgrades=0):
    outcome = state["screen_state"].get("transform_cards", {}).get(card_id)
    if outcome:
        value = card_value(state, outcome)
        if value is not None:
            return value + (1 if card_id.startswith("Strike_") else .5) - upgrades
    return None


def reward_score(state, option):
    if option["token"] == "skip":
        return 0.0
    if option["token"] == "choose:bowl" and state["screen_state"].get("bowl_available"):
        return .5
    if not option["token"].startswith("card:"):
        return None
    return card_value(state, state["screen_state"]["cards"][option["index"]])


def _boss_card_bonus(state, card_id, deck):
    boss = state.get("act_boss")
    act = state.get("act", 1)
    bonus = 0.0
    if act == 1:
        if boss == "Slime Boss":
            if card_id in {"Immolate", "Whirlwind", "Cleave", "Combust", "Shockwave"}:
                bonus += 0.9 / (1 + deck[card_id])
            elif card_id in {"Carnage", "Bludgeon", "Hemokinesis", "Fiend Fire", "Evolve"}:
                bonus += 0.65 / (1 + deck[card_id])
        elif boss == "Hexaghost":
            if card_id in {"Inflame", "Spot Weakness", "Demon Form", "Disarm", "Evolve", "Carnage", "Blood for Blood"}:
                bonus += 0.85 / (1 + deck[card_id])
            elif card_id in {"True Grit", "Second Wind", "Fiend Fire"}:
                bonus += 0.45 / (1 + deck[card_id])
        elif boss == "The Guardian":
            if card_id in {"Flame Barrier", "Power Through", "Impervious", "Shrug It Off", "Ghostly Armor", "Disarm", "Metallicize"}:
                bonus += 0.8 / (1 + deck[card_id])
            elif card_id in {"Clothesline", "Uppercut", "Spot Weakness"}:
                bonus += 0.5 / (1 + deck[card_id])
    elif act == 2:
        if boss == "The Champ" and card_id in ROLE_CARDS["scaling"]:
            bonus += 0.7 / (1 + deck[card_id])
        elif boss in {"The Collector", "Automaton"} and card_id in ROLE_CARDS["area"]:
            bonus += 0.5 / (1 + deck[card_id])
        if card_id in {"Disarm", "Flame Barrier", "Shockwave"}:
            bonus += 0.5 / (1 + deck[card_id])
    if state.get("ascension_level") == 20 and act >= 2:
        # A20 Heart preparation: Beat of Death, multi-hits, status flood, and fast scaling.
        if card_id in {"Feel No Pain", "Disarm", "Evolve", "Shockwave", "Dark Embrace", "Corruption", "Impervious", "Second Wind"}:
            bonus += 0.55 / (1 + deck[card_id])
        if card_id == "Flame Barrier" and deck["Flame Barrier"] == 0:
            bonus += 0.45
    return bonus


def _relic_card_bonus(card_id, card, relics, deck):
    bonus = 0.0
    cost = card.get("cost", 1)
    card_type = card.get("type")
    if "Dead Branch" in relics:
        if card_id == "Corruption":
            bonus += 4.5
        elif card_id in EXHAUST_SOURCES or card_id in SELF_EXHAUST:
            bonus += 1.2 / (1 + deck[card_id])
    if "Snecko Eye" in relics:
        if isinstance(cost, int) and cost >= 2:
            bonus += 1.2 + 0.5 * (cost - 2)
        elif cost == 0:
            bonus -= 1.0
        if card_id in ROLE_CARDS["draw"]:
            bonus += 0.65
    if "Mummified Hand" in relics and card_type == "POWER":
        bonus += 1.15
    if "Charon's Ashes" in relics and (card_id in EXHAUST_SOURCES or card_id in SELF_EXHAUST):
        bonus += 0.8 / (1 + deck[card_id])
    if "Medical Kit" in relics:
        if card_id in STATUS_GENERATORS:
            bonus += 1.1
        elif card_id in {"Feel No Pain", "Dark Embrace", "Evolve"}:
            bonus += 0.7
    if "Runic Pyramid" in relics:
        if card_id in {"Fiend Fire", "Second Wind", "True Grit", "Burning Pact", "Corruption", "Offering", "Bloodletting", "Seeing Red", "Spot Weakness", "Impervious", "Disarm", "Shockwave"}:
            bonus += 0.85
        elif card_id in STATUS_GENERATORS and "Medical Kit" not in relics and not has_exhaust_engine(deck, relics):
            bonus -= 1.2
    if "Necronomicon" in relics and card_type == "ATTACK" and isinstance(cost, int) and cost >= 2:
        bonus += 1.0
    if relics & {"Kunai", "Shuriken", "Ornamental Fan"} and card_type == "ATTACK" and isinstance(cost, int) and cost <= 1:
        bonus += 0.5
    if "Sundial" in relics and card_id in {"Pommel Strike", "Shrug It Off", "Dropkick", "Burning Pact"}:
        bonus += 0.85
    if "Tungsten Rod" in relics and card_id in SELF_DAMAGE_CARDS:
        bonus += 0.65
    return bonus


def card_value(state, card):
    deck = deck_counts(state)
    if not deck:
        return None
    card_id = card["id"]
    if card.get("type") in {"CURSE", "STATUS"}:
        return -5.0
    relics = relic_ids(state)
    counts = role_counts(deck)
    act = state.get("act", 1)
    floor = state.get("floor", 0)
    early = act == 1 and floor <= 7
    size = sum(deck.values())
    cost = card.get("cost", 1)
    energy = base_energy(state)
    card_type = card.get("type")

    needs = {
        "damage": 2.45 if early and counts["damage"] < 2 else 0.7 if counts["damage"] < 4 else 0.08,
        "block": 1.9 if act >= 2 and counts["block"] < 4 else 1.25 if counts["block"] < 2 else 0.2,
        "area": 1.85 if not counts["area"] and (act >= 2 or floor >= 5) else 0.85 if not counts["area"] else 0.15,
        "scaling": 2.15 if not counts["scaling"] and not early else 1.1 if counts["scaling"] < 2 else 0.20,
        "draw": 1.7 if counts["draw"] < 3 and not early else 0.95 if counts["draw"] < 2 else 0.20,
        "energy": 1.1 if energy == 3 and counts["energy"] == 0 and not early else 0.35 if counts["energy"] < 2 else 0.05,
        "status_clear": 0.7 if act >= 2 and counts["status_clear"] == 0 else 0.1,
    }

    # Slight extra dilution penalty once the deck grows large (unless Corruption/Dead Branch wants fuel).
    dilution = 0.02 if deck["Corruption"] > 0 and card_type == "SKILL" else 0.045
    value = -0.72 - 0.48 * deck[card_id] - max(0, size - 20) * dilution

    if card_id in DEPENDENCIES:
        supported = DEPENDENCIES[card_id] & (set(deck) | relics)
        if not supported:
            return -2.0
        value += 0.9

    if card_id in STRONG:
        value += 1.05 / (1 + 0.5 * deck[card_id])

    # Exhaust package synergies (only strong when supported by exhaust sources or enough exhaust cards)
    if card_id in {"Dark Embrace", "Feel No Pain"}:
        repeatable = any(deck[c] for c in EXHAUST_SOURCES) or "Dead Branch" in relics
        if repeatable:
            value += 1.95
        elif sum(deck[c] for c in SELF_EXHAUST) < 2:
            value -= 1.6
    if card_id == "Corruption":
        skills = sum(c.get("copies", 1) for c in deck_cards_list(state) if c.get("type") == "SKILL")
        value += min(1.5, skills * .16) + min(2.2, deck["Feel No Pain"] + deck["Dark Embrace"])
    if deck["Corruption"] > 0 and card_type == "SKILL":
        # Under Corruption, skills cost 0 and trigger Feel No Pain / Dark Embrace.
        value += 0.75 + (0.4 if isinstance(cost, int) and cost >= 2 else 0.0)
    if card_id in {"True Grit", "Second Wind", "Burning Pact", "Fiend Fire"} and (deck["Feel No Pain"] or deck["Dark Embrace"]):
        value += 0.9 / (1 + deck[card_id])
    if card_id == "Sentinel" and has_exhaust_engine(deck, relics):
        value += 1.1

    # Strength + multi-hit / Reaper sustain synergies
    if has_strength_scaling(deck, relics) and card_id in MULTI_HIT_ATTACKS:
        value += (1.5 if card_id == "Reaper" else 0.75) / (1 + deck[card_id])
    if card_id == "Reaper" and not has_strength_scaling(deck, relics):
        value -= 0.4
    if card_id == "Feed":
        # Early Feed compounds max HP across the entire run.
        value += 1.5 if act == 1 else 0.8 if act == 2 else -0.4
    if card_id in {"Immolate", "Shockwave"}:
        value += 1.65 / (1 + deck[card_id])
    if card_id in {"Cleave", "Immolate", "Whirlwind"} and early and counts["damage"] < 2:
        value += 1.2
    if card_id == "Evolve" and (sum(deck[c] for c in STATUS_GENERATORS) > 0 or "Mark of Pain" in relics):
        value += (1.75 if "Mark of Pain" in relics else 1.1) / (1 + deck[card_id])
    if card_id == "Power Through" and (deck["Second Wind"] or deck["Fiend Fire"] or deck["Evolve"] or "Medical Kit" in relics):
        value += 0.9 / (1 + deck[card_id])
    if card_id == "Disarm" and state.get("act_boss") in {"Hexaghost", "The Guardian", "The Champ"}:
        value += 1.0 / (1 + deck[card_id])

    if card.get("upgrades", 0) > 0:
        value += .55
    if card_id in LOW_VALUE:
        value -= 0.85

    # Energy-aware cost curve (skipped for Snecko Eye and Corruption Skills).
    if "Snecko Eye" not in relics and not (deck["Corruption"] > 0 and card_type == "SKILL"):
        if isinstance(cost, int) and cost >= 2:
            if energy >= 4:
                cost_penalty = 0.18
            elif early and counts["damage"] < 2:
                cost_penalty = 0.28
            else:
                cost_penalty = 0.46
            value -= (cost - 1) * cost_penalty
        elif cost == 0:
            value += 0.16

    if early and card_id in STRONG and card_id in ROLE_CARDS["damage"]:
        value += 0.3
    if early and card_id == "Clash" and state.get("ascension_level", 0) >= 10:
        value -= 1.8

    value += _boss_card_bonus(state, card_id, deck)
    value += _relic_card_bonus(card_id, card, relics, deck)
    return value + sum(needs[role] for role, cards in ROLE_CARDS.items() if card_id in cards)


def shop_relic_value(state, relic_id):
    base = RELIC_SHOP_VALUE.get(relic_id)
    if base is None:
        return None
    deck = deck_counts(state)
    relics = relic_ids(state)
    act = state.get("act", 1)
    hp_ratio = state.get("current_hp", 1) / max(1, state.get("max_hp", 1))
    value = base
    if relic_id == "Membership Card":
        value += 1.2 if act == 1 else 0.4 if act == 2 else -2.0
    elif relic_id == "Lee's Waffle":
        value += 2.2 if hp_ratio < 0.5 else 0.5 if hp_ratio < 0.75 else -1.5
    elif relic_id == "Medical Kit" and (sum(deck[c] for c in STATUS_GENERATORS) > 0 or "Mark of Pain" in relics):
        value += 1.5
    elif relic_id == "Charon's Ashes" and has_exhaust_engine(deck, relics):
        value += 1.3
    elif relic_id == "Dead Branch" and deck["Corruption"] > 0:
        value += 3.0
    elif relic_id == "Chemical X" and deck["Whirlwind"] > 0:
        value += 1.5
    elif relic_id == "Brimstone":
        # Brimstone wins Act 1-3 easily, but makes A20 Heart multi-hits lethal unless we have Disarm/Intangible.
        if state.get("ascension_level") == 20 and deck["Disarm"] == 0:
            value -= 1.5
    elif relic_id == "PreservedInsect" and act >= 3:
        value -= 1.2
    elif relic_id == "Meal Ticket" and act >= 3:
        value -= 1.5
    return value


def shop_score(state, option):
    if option["action"] in {"leave", "return", "cancel"}:
        return 0
    if option["action"] != "choose":
        return None
    inventory = state["screen_state"]
    name = option["token"].removeprefix("choose:")
    if name == "purge" and inventory.get("purge_available"):
        deck = state["decision"]["context"].get("deck") or {}
        removable = [
            card for card in deck.get("cards", [])
            if card["id"] not in {"AscendersBane", "CurseOfTheBell", "Necronomicurse"}
        ]
        if any(card.get("type") == "CURSE" for card in removable):
            return 4.2
        if any(card["id"].startswith(("Strike_", "Defend_")) for card in removable):
            return 1.25 - inventory["purge_cost"] / 170
        return None
    # The shop's choice indices omit unaffordable stock and can include purge at index zero.
    for group in ("cards", "relics", "potions"):
        for item in inventory.get(group, []):
            if item["name"].casefold() != name or item["price"] > state["gold"]:
                continue
            if group == "cards":
                value = card_value(state, item)
                return None if value is None else value - item["price"] / 65
            if group == "potions":
                if not any(p["id"] == "Potion Slot" for p in state.get("potions", [])):
                    return None
                value = POTION_SHOP_VALUE.get(item["id"], 0.8)
                # Potions are worth more right before Act 1/2/3 bosses or Heart.
                if state.get("floor", 0) in {14, 15, 31, 32, 48, 49, 53, 54}:
                    value += 0.5
                return value - item["price"] / 65
            value = shop_relic_value(state, item["id"])
            return None if value is None else value - item["price"] / 110
    return None


def boss_relic_score(state, option):
    if option["action"] != "choose":
        return None
    relics_offered = state.get("screen_state", {}).get("relics", [])
    if option["index"] >= len(relics_offered):
        return None
    relic = relics_offered[option["index"]]["id"]
    deck = deck_counts(state)
    owned = relic_ids(state)
    act = state.get("act", 1)
    cards = deck_cards_list(state)

    if relic == "Velvet Choker":
        cheap = sum(deck[c] for c in (
            "Anger", "Offering", "Corruption", "Blade Dance", "Adrenaline",
            "Calculated Gamble", "Claw", "Scrape", "FlurryOfBlows", "Bloodletting", "Dropkick",
        ))
        penalty = 2.5 if ("Dead Branch" in owned or deck["Corruption"] > 0) else 0.0
        return 2.9 - min(3, cheap) * .75 - penalty
    if relic == "Mark of Pain":
        can_clear_wounds = deck["Evolve"] or deck["Second Wind"] or deck["Fiend Fire"] or "Medical Kit" in owned
        return 3.3 if can_clear_wounds else 1.6
    if relic == "Runic Pyramid":
        # Snecko Eye + Runic Pyramid is a classic run-ending hand clog trap.
        if "Snecko Eye" in owned:
            return -3.0
        bonus = 0.6 if (deck["Fiend Fire"] or deck["Second Wind"] or deck["Corruption"] or deck["Offering"]) else 0.0
        return 3.6 + bonus
    if relic == "Snecko Eye":
        if "Runic Pyramid" in owned:
            return -3.0
        high_cost = sum(
            c.get("copies", 1) for c in cards
            if isinstance(c.get("cost"), int) and c["cost"] >= 2
        )
        zero_cost = sum(c.get("copies", 1) for c in cards if c.get("cost") == 0)
        return 2.8 + min(1.5, high_cost * 0.35) - min(1.5, zero_cost * 0.3)
    if relic == "Coffee Dripper":
        sustain = (
            ("Burning Blood" in owned)
            + ("Black Blood" in owned) * 2
            + ("Meat on the Bone" in owned) * 2
            + ("Eternal Feather" in owned)
            + ("Meal Ticket" in owned)
            + (deck["Reaper"] > 0) * 2
            + (deck["Feed"] > 0)
        )
        return 2.6 + min(1.3, sustain * 0.45) - (0.6 if "Regal Pillow" in owned else 0.0)
    if relic == "Fusion Hammer":
        return 3.6 if (deck["Apotheosis"] > 0 or deck["LessonLearned"] > 0) else 3.1
    if relic == "Cursed Key":
        bonus = 0.7 if "Omamori" in owned else 0.0
        if state.get("keys", {}).get("sapphire") is False:
            bonus += 0.35
        return 3.4 + bonus
    if relic == "Sozu":
        penalty = 1.0 if (owned & {"White Beast Statue", "Potion Belt", "Toy Ornithopter", "Sacred Bark"}) else 0.0
        return 2.2 - penalty
    if relic == "Ectoplasm":
        penalty = 0.9 if (owned & {"Membership Card", "Maw Bank", "Golden Idol", "The Courier"}) else 0.0
        return (2.9 if act <= 1 else 2.2) - penalty
    if relic == "Philosopher's Stone":
        # Extra enemy strength hurts badly against Byrds / Book of Stabbing / Heart without Disarm.
        return 3.1 if deck["Disarm"] > 0 or deck["Flame Barrier"] > 0 else 2.4
    if relic == "Pandora's Box":
        basics = sum(copies for cid, copies in deck.items() if cid.startswith(("Strike_", "Defend_")))
        return 1.2 + min(2.4, basics * 0.3)
    if relic == "Busted Crown":
        return 0.4 if act == 1 else 1.8
    if relic == "SlaversCollar":
        return 2.5 if act >= 2 else 1.9

    return {
        "Runic Dome": 3.0,
        "Black Blood": 2.4,
        "Calling Bell": 2.2,
        "Empty Cage": 2.0,
        "Astrolabe": 2.6,
        "Tiny House": 1.1,
        "Sacred Bark": 2.1,
        "Black Star": 2.5 if act == 1 else 1.5,
        "Runic Cube": 2.9,
        "Ring of the Serpent": 2.8,
        "WristBlade": 1.4,
        "HoveringKite": 1.6,
        "Nuclear Battery": 2.9,
        "Inserter": 2.3,
        "FrozenCore": 2.6,
        "HolyWater": 2.1,
        "VioletLotus": 2.2,
    }.get(relic, 1.0)


def _observed_hp_loss(state, room_symbol):
    """Exponentially weighted recent actual HP loss for this run, if available."""
    history = state.get("decision", {}).get("context", {}).get("combat_history") or ()
    if not history:
        return None
    act = state.get("act", 1)
    want_elite = room_symbol == "E"
    matching = [
        entry["hp_loss"] for entry in history
        if entry.get("act") == act
        and (entry.get("room_type") == "MonsterRoomElite") == want_elite
        and isinstance(entry.get("hp_loss"), (int, float))
    ]
    if not matching:
        return None
    weight = 1.0
    total = 0.0
    weights = 0.0
    for loss in reversed(matching[-5:]):
        total += loss * weight
        weights += weight
        weight *= 0.7
    return total / weights


def _fight_sustain(relics, deck):
    heal = 0.0
    if "Burning Blood" in relics:
        heal += 6.0
    if "Black Blood" in relics:
        heal += 12.0
    if "Blood Vial" in relics:
        heal += 2.0
    if deck["Reaper"] > 0 and has_strength_scaling(deck, relics):
        heal += 10.0
    return heal


def path_score(state, path):
    act = state.get("act", 1)
    floor = state.get("floor", 0)
    hp = float(state["current_hp"])
    maximum = float(max(1, state["max_hp"]))
    gold = float(state["gold"])
    deck_counter = deck_counts(state)
    deck = role_counts(deck_counter)
    relics = relic_ids(state)
    potions = sum(
        item["id"] not in {"Potion Slot", "Fruit Juice", "EntropicBrew"}
        for item in state.get("potions", ())
    )
    energy = base_energy(state)
    sustain = _fight_sustain(relics, deck_counter)
    obs_normal = _observed_hp_loss(state, "M")
    obs_elite = _observed_hp_loss(state, "E")
    maw_bank = "Maw Bank" in relics
    ectoplasm = "Ectoplasm" in relics

    value = 0.0
    for distance, room in enumerate(path):
        early = act == 1 and floor + distance < 6
        danger = max(0.0, 1.0 - hp / maximum)
        reward = 0.0
        if room == "M":
            base_loss = max(
                1.5,
                (7.0 if early else (11.0 if act == 1 else 14.0))
                - min(5, deck["damage"] + deck["block"]) * 0.85
                - (energy - 3) * 2.0
                - sustain * 0.65,
            )
            net_loss = 0.55 * obs_normal + 0.45 * base_loss if obs_normal is not None else base_loss
            hp = min(maximum, hp - net_loss)
            if "Meat on the Bone" in relics and hp <= maximum * 0.5 and hp > 0:
                hp = min(maximum, hp + 12.0)
            if not ectoplasm:
                gold += 16.0
            reward = 3.4 if early and deck["damage"] < 2 else 1.4 - 2.3 * danger
        elif room == "E":
            weak = (
                max(0, 2 - deck["damage"]) if act == 1
                else max(0, 3 - deck["block"]) + (0 if deck["area"] else 1)
            )
            base_loss = (26.0 if act == 1 else 35.0) + weak * 5.0 - min(2, potions) * 3.0 - (energy - 3) * 2.5 - sustain * 0.5
            if "PreservedInsect" in relics:
                base_loss *= 0.75
            if "Sling" in relics:
                base_loss -= 4.0
            base_loss = max(8.0 if act >= 2 else 4.0, base_loss)
            net_loss = 0.5 * obs_elite + 0.5 * base_loss if obs_elite is not None else base_loss
            elite_bonus = 2.2 if "Black Star" in relics else 0.0
            reward = 5.8 + elite_bonus - weak * 1.7 - max(0.0, net_loss + maximum * .32 - hp) * .45
            hp = min(maximum, hp - net_loss)
            if "Meat on the Bone" in relics and hp <= maximum * 0.5 and hp > 0:
                hp = min(maximum, hp + 12.0)
            if not ectoplasm:
                gold += 28.0
            potions = max(0, potions - 1)
        elif room == "R":
            if "Eternal Feather" in relics:
                hp = min(maximum, hp + (sum(deck_counter.values()) // 5) * 3.0)
            can_rest = "Coffee Dripper" not in relics and "Mark of the Bloom" not in relics
            can_smith = "Fusion Hammer" not in relics
            if can_rest and hp < maximum * .63:
                heal = maximum * 0.3 + (15.0 if "Regal Pillow" in relics else 0.0)
                hp = min(maximum, hp + heal)
                reward = 2.7 + danger * 1.9
            elif can_smith:
                reward = 2.6
            elif relics & {"Shovel", "Girya", "Peace Pipe"}:
                reward = 2.4
            else:
                reward = 0.4
        elif room == "$":
            if "Meal Ticket" in relics and "Mark of the Bloom" not in relics:
                hp = min(maximum, hp + 15.0)
            shop_threshold = 120 if "Membership Card" in relics else 145
            if maw_bank and gold < 260:
                reward = -0.8
            else:
                reward = 3.3 if gold >= shop_threshold else 1.4 if gold >= 85 else -1.4
                if "Meal Ticket" in relics and hp < maximum * 0.75:
                    reward += 1.2
                gold = max(0.0, gold - 125.0)
                maw_bank = False
        elif room == "?":
            if "SsserpentHead" in relics and not ectoplasm:
                gold += 50.0
            reward = 0.8 if early and deck["damage"] < 2 else (2.1 if "SsserpentHead" in relics else 1.7)
        elif room == "T":
            reward = 3.0
        if hp <= 0:
            return value - 30.0 * (.84 ** distance)
        value += (reward - max(0.0, maximum * .2 - hp) * .32) * (.84 ** distance)
    return value
