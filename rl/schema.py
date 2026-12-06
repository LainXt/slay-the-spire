"""Canonical vocabularies and tensor dimensions for the out-of-combat RL policy."""

import hashlib

from run_strategy import (
    ENERGY_RELICS, POTION_SHOP_VALUE, RELIC_SHOP_VALUE, ROLE_CARDS, STRONG, UPGRADE_TIERS,
)

# Entity embedding vocabulary layout:
#   0 = padding
#   1..N = known canonical IDs (cards, relics, potions, rooms, special tokens)
#   N+1..VOCAB_SIZE-1 = deterministic blake2b hash buckets for unseen IDs
VOCAB_SIZE = 1024
MAX_DECK_ITEMS = 48
MAX_RELICS = 32
GLOBAL_DIM = 36
DECK_ITEM_DIM = 12
CAND_DIM = 24

SCREEN_VOCAB = {
    "NONE": 0,
    "MAP": 1,
    "CARD_REWARD": 2,
    "SHOP_SCREEN": 3,
    "REST": 4,
    "BOSS_REWARD": 5,
    "EVENT": 6,
    "GRID": 7,
    "COMBAT_REWARD": 8,
    "CHEST": 9,
    "SHOP_ROOM": 10,
}
NUM_SCREENS = len(SCREEN_VOCAB) + 1  # +1 for unknown

ACTION_KIND_VOCAB = {
    "other": 0,
    "card": 1,
    "skip": 2,
    "bowl": 3,
    "room": 4,
    "boss": 5,
    "shop_card": 6,
    "shop_relic": 7,
    "shop_potion": 8,
    "purge": 9,
    "leave": 10,
    "rest": 11,
    "smith": 12,
    "recall": 13,
    "lift": 14,
    "dig": 15,
    "toke": 16,
    "boss_relic": 17,
    "event_choice": 18,
    "grid_card": 19,
    "confirm": 20,
    "proceed": 21,
}
NUM_ACTION_KINDS = len(ACTION_KIND_VOCAB)

BOSS_VOCAB = {
    None: 0,
    "Slime Boss": 1,
    "Hexaghost": 2,
    "The Guardian": 3,
    "The Champ": 4,
    "Champ": 4,
    "The Collector": 5,
    "Automaton": 6,
    "Bronze Automaton": 6,
    "Awakened One": 7,
    "Time Eater": 8,
    "Donu and Deca": 9,
    "Corrupt Heart": 10,
    "The Heart": 10,
}
NUM_BOSSES = 12

_KNOWN_ENTITIES = sorted(
    set().union(*ROLE_CARDS.values())
    | set(STRONG)
    | set(UPGRADE_TIERS)
    | set(ENERGY_RELICS)
    | set(RELIC_SHOP_VALUE)
    | set(POTION_SHOP_VALUE)
    | {
        "Strike_R", "Defend_R", "Bash", "AscendersBane", "CurseOfTheBell", "Necronomicurse",
        "Burning Blood", "Black Blood", "Snecko Eye", "Runic Pyramid", "Runic Cube",
        "Pandora's Box", "Empty Cage", "Astrolabe", "Calling Bell", "Tiny House",
        "Black Star", "Sacred Bark", "Mark of the Bloom", "Wound", "Burn", "Dazed", "Slimed",
        "room:M", "room:E", "room:R", "room:$", "room:?", "room:T", "boss", "skip", "purge", "leave",
    }
)
ENTITY_TO_ID = {name: idx for idx, name in enumerate(_KNOWN_ENTITIES, start=1)}
_HASH_START = len(ENTITY_TO_ID) + 1
_HASH_BUCKETS = max(1, VOCAB_SIZE - _HASH_START)


def entity_id(name):
    """Deterministically map any card, relic, potion, room, or event string to an embedding index."""
    if not name:
        return 0
    key = str(name)
    known = ENTITY_TO_ID.get(key)
    if known is not None:
        return known
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
    return _HASH_START + (int.from_bytes(digest, "big") % _HASH_BUCKETS)


def screen_id(screen_type):
    return SCREEN_VOCAB.get(screen_type, len(SCREEN_VOCAB))


def boss_id(act_boss):
    return BOSS_VOCAB.get(act_boss, 11 if act_boss else 0)
