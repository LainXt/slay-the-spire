#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "combat/BattleContext.h"
#include "constants/Cards.h"
#include "constants/Events.h"
#include "constants/MonsterEncounters.h"
#include "constants/Potions.h"
#include "constants/Relics.h"
#include "game/GameContext.h"
#include "game/Neow.h"
#include "sim/search/GameAction.h"
#include "sim/search/ScumSearchAgent2.h"

namespace sts_rl {

namespace py = pybind11;

inline py::dict card_to_dict(const sts::Card &c) {
    py::dict d;
    d["id"] = sts::getCardStringId(c.id);
    d["name"] = c.getName();
    d["type"] = sts::cardTypeStrings[static_cast<int>(c.getType())];
    d["rarity"] = sts::cardRarityStrings[static_cast<int>(c.getRarity())];
    d["upgrades"] = c.getUpgraded();
    d["cost"] = sts::getEnergyCost(c.id, c.isUpgraded());
    return d;
}

inline py::dict rl_snapshot(const sts::GameContext &gc) {
    py::dict snap;
    snap["act"] = gc.act;
    snap["floor"] = gc.floorNum;
    snap["ascension"] = gc.ascension;
    snap["cur_hp"] = gc.curHp;
    snap["max_hp"] = gc.maxHp;
    snap["gold"] = gc.gold;
    snap["outcome"] = static_cast<int>(gc.outcome);
    snap["screen_state"] = static_cast<int>(gc.screenState);
    snap["boss"] = sts::monsterEncounterStrings[static_cast<int>(gc.boss)];
    snap["cur_event"] = sts::eventGameNames[static_cast<int>(gc.curEvent)];
    snap["cur_room"] = static_cast<int>(gc.curRoom);
    snap["blue_key"] = gc.blueKey;
    snap["green_key"] = gc.greenKey;
    snap["red_key"] = gc.redKey;

    py::list deck;
    for (const auto &c : gc.deck.cards) {
        deck.append(card_to_dict(c));
    }
    snap["deck"] = deck;

    py::list relics;
    for (const auto &r : gc.relics.relics) {
        py::dict rd;
        const char *rid = sts::relicIds[static_cast<int>(r.id)];
        rd["id"] = rid;
        rd["name"] = sts::getRelicName(r.id);
        rd["counter"] = r.data;
        relics.append(rd);
    }
    snap["relics"] = relics;

    py::list potions;
    for (int i = 0; i < gc.potionCapacity; ++i) {
        py::dict pd;
        const auto p = gc.potions[i];
        const bool empty = (p == sts::Potion::EMPTY_POTION_SLOT || p == sts::Potion::INVALID);
        const char *pid = empty ? "Potion Slot" : sts::potionIds[static_cast<int>(p)];
        pd["id"] = pid;
        pd["name"] = empty ? "Potion Slot" : sts::getPotionName(p);
        pd["can_use"] = !empty;
        pd["requires_target"] = !empty && sts::potionRequiresTarget(p);
        potions.append(pd);
    }
    snap["potions"] = potions;

    // Map DAG for route planning
    py::list map_nodes;
    py::list next_nodes;
    bool boss_available = false;
    if (gc.map != nullptr) {
        for (int y = 0; y < 15; ++y) {
            for (int x = 0; x < 7; ++x) {
                const auto &n = gc.map->nodes[y][x];
                if (n.room == sts::Room::NONE || n.room == sts::Room::INVALID) {
                    continue;
                }
                py::dict nd;
                nd["x"] = n.x;
                nd["y"] = n.y;
                std::string sym(1, n.getRoomSymbol());
                nd["symbol"] = sym;
                nd["burning_elite"] = (n.x == gc.map->burningEliteX && n.y == gc.map->burningEliteY);
                py::list children;
                for (int e = 0; e < n.edgeCount; ++e) {
                    py::dict ch;
                    ch["x"] = n.edges[e];
                    ch["y"] = y + 1;
                    children.append(ch);
                }
                nd["children"] = children;
                map_nodes.append(nd);
            }
        }
        if (gc.curMapNodeY == 14) {
            boss_available = true;
        } else if (gc.curMapNodeY == -1) {
            for (int x = 0; x < 7; ++x) {
                const auto &n = gc.map->nodes[0][x];
                if (n.edgeCount > 0) {
                    py::dict nd;
                    nd["x"] = n.x;
                    nd["y"] = n.y;
                    nd["symbol"] = std::string(1, n.getRoomSymbol());
                    nd["burning_elite"] = (n.x == gc.map->burningEliteX && n.y == gc.map->burningEliteY);
                    next_nodes.append(nd);
                }
            }
        } else if (gc.curMapNodeY >= 0 && gc.curMapNodeY < 14) {
            const auto &cur = gc.map->getNode(gc.curMapNodeX, gc.curMapNodeY);
            for (int e = 0; e < cur.edgeCount; ++e) {
                const auto &n = gc.map->getNode(cur.edges[e], gc.curMapNodeY + 1);
                py::dict nd;
                nd["x"] = n.x;
                nd["y"] = n.y;
                nd["symbol"] = std::string(1, n.getRoomSymbol());
                nd["burning_elite"] = (n.x == gc.map->burningEliteX && n.y == gc.map->burningEliteY);
                next_nodes.append(nd);
            }
        }
    }
    snap["map"] = map_nodes;
    snap["next_nodes"] = next_nodes;
    snap["boss_available"] = boss_available;

    // Boss relics
    py::list boss_relics;
    if (gc.screenState == sts::ScreenState::BOSS_RELIC_REWARDS) {
        for (int i = 0; i < 3; ++i) {
            py::dict br;
            br["id"] = sts::relicIds[static_cast<int>(gc.info.bossRelics[i])];
            br["name"] = sts::getRelicName(gc.info.bossRelics[i]);
            boss_relics.append(br);
        }
    }
    snap["boss_relics"] = boss_relics;

    // Rewards container
    py::dict rewards;
    const auto &rc = gc.info.rewardsContainer;
    rewards["gold_count"] = rc.goldRewardCount;
    rewards["emerald_key"] = rc.emeraldKey;
    rewards["sapphire_key"] = rc.sapphireKey;
    py::list card_rewards;
    for (int i = 0; i < rc.cardRewardCount; ++i) {
        py::list pack;
        for (int j = 0; j < rc.cardRewards[i].size(); ++j) {
            pack.append(card_to_dict(rc.cardRewards[i][j]));
        }
        card_rewards.append(pack);
    }
    rewards["card_rewards"] = card_rewards;
    py::list r_relics;
    for (int i = 0; i < rc.relicCount; ++i) {
        r_relics.append(sts::relicIds[static_cast<int>(rc.relics[i])]);
    }
    rewards["relics"] = r_relics;
    py::list r_potions;
    for (int i = 0; i < rc.potionCount; ++i) {
        r_potions.append(sts::potionIds[static_cast<int>(rc.potions[i])]);
    }
    rewards["potions"] = r_potions;
    snap["rewards"] = rewards;

    // Shop stock
    py::dict shop;
    if (gc.screenState == sts::ScreenState::SHOP_ROOM) {
        const auto &sh = gc.info.shop;
        shop["purge_cost"] = sh.removeCost;
        shop["purge_available"] = (sh.removeCost >= 0);
        py::list scards;
        for (int i = 0; i < 7; ++i) {
            if (sh.cardPrice(i) >= 0 && sh.cards[i].id != sts::CardId::INVALID) {
                py::dict cd = card_to_dict(sh.cards[i]);
                cd["price"] = sh.cardPrice(i);
                cd["shop_idx"] = i;
                scards.append(cd);
            }
        }
        py::list srelics;
        for (int i = 0; i < 3; ++i) {
            if (sh.relicPrice(i) >= 0 && sh.relics[i] != sts::RelicId::INVALID) {
                py::dict rd;
                rd["id"] = sts::relicIds[static_cast<int>(sh.relics[i])];
                rd["name"] = sts::getRelicName(sh.relics[i]);
                rd["price"] = sh.relicPrice(i);
                rd["shop_idx"] = i;
                srelics.append(rd);
            }
        }
        py::list spotions;
        for (int i = 0; i < 3; ++i) {
            if (sh.potionPrice(i) >= 0 && sh.potions[i] != sts::Potion::INVALID && sh.potions[i] != sts::Potion::EMPTY_POTION_SLOT) {
                py::dict pd;
                pd["id"] = sts::potionIds[static_cast<int>(sh.potions[i])];
                pd["name"] = sts::getPotionName(sh.potions[i]);
                pd["price"] = sh.potionPrice(i);
                pd["shop_idx"] = i;
                spotions.append(pd);
            }
        }
        shop["cards"] = scards;
        shop["relics"] = srelics;
        shop["potions"] = spotions;
    }
    snap["shop"] = shop;

    // Card select screen
    py::dict csel;
    if (gc.screenState == sts::ScreenState::CARD_SELECT) {
        csel["type"] = static_cast<int>(gc.info.selectScreenType);
        csel["count"] = gc.info.toSelectCount;
        py::list cards;
        for (int i = 0; i < gc.info.toSelectCards.size(); ++i) {
            cards.append(card_to_dict(gc.info.toSelectCards[i].card));
        }
        csel["cards"] = cards;
    }
    snap["card_select"] = csel;

    // Neow opening options (exact bonus + drawback strings)
    py::list neow_opts;
    if (gc.screenState == sts::ScreenState::EVENT_SCREEN && gc.curEvent == sts::Event::NEOW) {
        for (int i = 0; i < 4; ++i) {
            const auto &opt = gc.info.neowRewards[i];
            py::dict nd;
            nd["bonus"] = sts::Neow::bonusStrings[static_cast<int>(opt.r)];
            nd["drawback"] = sts::Neow::drawbackStrings[static_cast<int>(opt.d)];
            nd["bonus_id"] = static_cast<int>(opt.r);
            nd["drawback_id"] = static_cast<int>(opt.d);
            neow_opts.append(nd);
        }
    }
    snap["neow_options"] = neow_opts;

    // All legal out-of-combat GameActions
    py::list actions;
    for (const auto &a : sts::search::GameAction::getAllActionsInState(gc)) {
        py::dict ad;
        ad["bits"] = a.bits;
        ad["idx1"] = a.getIdx1();
        ad["idx2"] = a.getIdx2();
        ad["rtype"] = static_cast<int>(a.getRewardsActionType());
        actions.append(ad);
    }
    snap["actions"] = actions;
    return snap;
}

template <typename AgentClass, typename GcClass>
void register_rl_bindings(py::module_ &m, AgentClass &agent, GcClass &gameContext) {
    agent.def("play_battle", [](sts::search::ScumSearchAgent2 &self, sts::GameContext &gc) {
        if (gc.outcome != sts::GameOutcome::UNDECIDED || gc.screenState != sts::ScreenState::BATTLE) {
            return;
        }
        sts::BattleContext bc;
        bc.init(gc);
        self.playoutBattle(bc);
        bc.exitBattle(gc);
    }, "Run MCTS combat search for the current battle only and return control to Python.");

    gameContext.def("rl_snapshot", &rl_snapshot, "Return structured out-of-combat snapshot and legal actions.");
    gameContext.def("rl_execute_action", [](sts::GameContext &gc, std::uint32_t bits) {
        sts::search::GameAction(bits).execute(gc);
    }, "Execute an encoded sts::search::GameAction on this GameContext.");
}

} // namespace sts_rl
