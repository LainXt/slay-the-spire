"""Canonical vocabularies and tensor dimensions for the out-of-combat RL policy."""

import hashlib
import re

from canonical_ids import canonical_boss_id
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
LEGACY_GLOBAL_DIM = 36
GLOBAL_DIM = 48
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
        "Strike_R", "Defend_R", "Bash",
        "Strike_G", "Defend_G", "Neutralize", "Survivor",
        "Strike_B", "Defend_B", "Zap", "Dualcast",
        "Strike_P", "Defend_P", "Eruption", "Vigilance",
        "AscendersBane", "CurseOfTheBell", "Necronomicurse",
        "Burning Blood", "Black Blood",
        "Ring of the Snake", "Ring of the Serpent", "HoveringKite", "WristBlade",
        "Cracked Core", "FrozenCore", "Inserter", "Nuclear Battery",
        "PureWater", "HolyWater", "VioletLotus",
        "Snecko Eye", "Runic Pyramid", "Runic Cube",
        "Pandora's Box", "Empty Cage", "Astrolabe", "Calling Bell", "Tiny House",
        "Black Star", "SacredBark", "Mark of the Bloom", "Wound", "Burn", "Dazed", "Slimed",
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
    canon = canonical_boss_id(act_boss)
    return BOSS_VOCAB.get(canon, 11 if canon else 0)


_EVENT_ID_CANON = {
    "neow event": "neow",
    "neow": "neow",
    "council of ghosts": "ghosts",
    "ghosts": "ghosts",
    "mindbloom": "mindbloom",
    "mind bloom": "mindbloom",
    "ancient writing": "back to basics",
    "back to basics": "back to basics",
    "sensorystone": "sensory stone",
    "sensory stone": "sensory stone",
}

_ZH_TO_EN_EVENT_LABEL = {
    "离开": "leave",
    "对话": "talk",
    "交谈": "talk",
    "阅读": "read",
    "继续阅读": "read",
    "睡觉": "sleep",
    "走进": "enter",
    "战斗": "fight",
    "付钱": "pay",
    "我即战争": "i am war",
    "我即觉醒": "i am awake",
    "我即富有": "i am rich",
    "我即健康": "i am healthy",
    "接受": "accept",
    "拒绝": "refuse",
    "香蕉": "banana",
    "甜甜圈": "donut",
    "盒子": "box",
    "简化": "simplicity",
    "优雅": "elegance",
    "伸手进去": "reach inside",
    "拿走": "take",
    "躲藏": "hide",
    "猛砸": "smash",
    "逃跑": "outrun",
    "停止": "stop",
    "成长": "grow",
    "遗忘": "forget",
    "改变": "change",
    "回忆": "recall",
    "锻造": "forge",
    "搜索": "search",
    "搜寻": "search",
    "祈祷": "pray",
    "净化": "purify",
    "变化": "transform",
    "复制": "duplicate",
    "拥抱疯狂": "embrace madness",
    "集中精神": "focus",
    "原路返回": "retrace your steps",
}


def canonical_neow_token(text):
    """Map English or Chinese Neow blessing text to a language-independent token."""
    raw = str(text or "").casefold().strip().rstrip(".。!！")
    if raw in {"talk", "交谈", "对话"}:
        return "neow:talk"
    if raw in {"leave", "离开"}:
        return "neow:leave"
    if re.search(r"boss relic|replace your starter relic|lose your starter relic|替换你的初始遗物|随机获得一件boss遗物", raw):
        return "neow:boss_swap"

    if re.search(r"rare relic|稀有遗物", raw):
        bonus = "rare_relic"
    elif re.search(r"common relic|普通遗物", raw):
        bonus = "common_relic"
    elif re.search(r"neow'?s lament|1 hp|1\s*点生命", raw):
        bonus = "lament"
    elif re.search(r"250\s*(?:gold|金币)", raw):
        bonus = "gold_250"
    elif re.search(r"100\s*(?:gold|金币)", raw):
        bonus = "gold_100"
    elif re.search(r"(?:three|3)\s*(?:random\s*)?potions?|3\s*瓶药水", raw):
        bonus = "potions_3"
    elif re.search(r"remove\s*(?:two|2)|移除\s*2", raw):
        bonus = "remove_2"
    elif re.search(r"transform\s*(?:two|2)|变化\s*2", raw):
        bonus = "transform_2"
    elif re.search(r"choose a rare colorless|选择一张稀有无色", raw):
        bonus = "colorless_rare"
    elif re.search(r"colorless|无色牌", raw):
        bonus = "colorless_choose"
    elif re.search(r"choose a rare card|选择一张稀有牌", raw):
        bonus = "rare_card_choose"
    elif re.search(r"random rare card|随机获得一张稀有牌", raw):
        bonus = "rare_card_rand"
    elif re.search(r"choose a card|选择一张牌", raw):
        bonus = "card_choose"
    elif re.search(r"remove a card|移除一张牌", raw):
        bonus = "remove_1"
    elif re.search(r"upgrade a card|升级一张牌", raw):
        bonus = "upgrade_1"
    elif re.search(r"transform a card|变化一张牌", raw):
        bonus = "transform_1"
    elif re.search(r"max hp\s*\+\s*20%|最大生命值\s*\+\s*1[4-9]", raw):
        bonus = "max_hp_20"
    elif re.search(r"max hp\s*\+|最大生命值\s*\+", raw):
        bonus = "max_hp_10"
    else:
        bonus = raw

    drawback = ""
    if re.search(r"obtain a curse|curse|被诅咒|诅咒", raw):
        drawback = ":curse"
    elif re.search(r"lose all gold|失去所有金币", raw):
        drawback = ":no_gold"
    elif re.search(r"max hp\s*-|失去.*最大生命", raw):
        drawback = ":max_hp_loss"
    elif re.search(r"take\s*\d+%?\s*(?:hp\s*)?damage|lose\s*\d+\s*hp|失去\s*\d+\s*点?生命", raw):
        drawback = ":damage"
    return f"neow:{bonus}{drawback}"


def canonical_event_token(event_id, label, text=""):
    """Normalize English/Chinese event IDs and option labels into one shared semantic key."""
    ev_raw = str(event_id or "").casefold().strip()
    ev = _EVENT_ID_CANON.get(ev_raw, ev_raw)
    lbl_raw = str(label or "").casefold().strip().rstrip(".。!！")
    if ev == "neow":
        return canonical_neow_token(text or lbl_raw)
    lbl = _ZH_TO_EN_EVENT_LABEL.get(lbl_raw, lbl_raw)
    return f"{ev}:{lbl}" if ev else lbl
