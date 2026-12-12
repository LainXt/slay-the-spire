#pragma once

#include <pybind11/numpy.h>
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
#include "sim/search/BattleScumSearcher2.h"
#include "sim/search/CombatNN.h"
#include "sim/search/GpuMcts.h"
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

inline py::dict card_instance_to_dict(const sts::CardInstance &c, const sts::BattleContext &bc) {
    py::dict d;
    d["id"] = sts::getCardStringId(c.id);
    d["name"] = c.getName();
    d["type"] = sts::cardTypeStrings[static_cast<int>(c.getType())];
    d["upgrades"] = c.getUpgradeCount();
    d["cost"] = c.isFreeToPlay(bc) ? 0 : static_cast<int>(c.costForTurn);
    d["free_to_play_once"] = c.freeToPlayOnce;
    d["is_playable"] = c.canUseOnAnyTarget(bc);
    d["has_target"] = c.requiresTarget();
    d["exhausts"] = c.doesExhaust();
    d["ethereal"] = c.isEthereal();
    return d;
}

inline py::list player_powers_list(const sts::Player &p) {
    py::list out;
    auto push = [&](const char *id, int amt) {
        if (amt != 0) {
            py::dict d;
            d["id"] = id;
            d["amount"] = amt;
            out.append(d);
        }
    };
    push("Strength", p.strength);
    push("Dexterity", p.dexterity);
    push("Artifact", p.artifact);
    push("Focus", p.focus);
    if (p.hasStatus<PlayerStatus::VULNERABLE>()) push("Vulnerable", p.getStatus<PlayerStatus::VULNERABLE>());
    if (p.hasStatus<PlayerStatus::WEAK>()) push("Weakened", p.getStatus<PlayerStatus::WEAK>());
    if (p.hasStatus<PlayerStatus::FRAIL>()) push("Frail", p.getStatus<PlayerStatus::FRAIL>());
    if (p.hasStatus<PlayerStatus::INTANGIBLE>()) push("Intangible", p.getStatus<PlayerStatus::INTANGIBLE>());
    if (p.hasStatus<PlayerStatus::CORRUPTION>()) push("Corruption", 1);
    if (p.hasStatus<PlayerStatus::BARRICADE>()) push("Barricade", 1);
    if (p.hasStatus<PlayerStatus::FEEL_NO_PAIN>()) push("Feel No Pain", p.getStatus<PlayerStatus::FEEL_NO_PAIN>());
    if (p.hasStatus<PlayerStatus::DARK_EMBRACE>()) push("Dark Embrace", p.getStatus<PlayerStatus::DARK_EMBRACE>());
    if (p.hasStatus<PlayerStatus::DEMON_FORM>()) push("Demon Form", p.getStatus<PlayerStatus::DEMON_FORM>());
    if (p.hasStatus<PlayerStatus::METALLICIZE>()) push("Metallicize", p.getStatus<PlayerStatus::METALLICIZE>());
    if (p.hasStatus<PlayerStatus::PLATED_ARMOR>()) push("Plated Armor", p.getStatus<PlayerStatus::PLATED_ARMOR>());
    if (p.hasStatus<PlayerStatus::EVOLVE>()) push("Evolve", p.getStatus<PlayerStatus::EVOLVE>());
    if (p.hasStatus<PlayerStatus::JUGGERNAUT>()) push("Juggernaut", p.getStatus<PlayerStatus::JUGGERNAUT>());
    if (p.hasStatus<PlayerStatus::NO_DRAW>()) push("No Draw", 1);
    if (p.hasStatus<PlayerStatus::CONFUSED>()) push("Confused", 1);
    if (p.hasStatus<PlayerStatus::DOUBLE_TAP>()) push("Double Tap", p.getStatus<PlayerStatus::DOUBLE_TAP>());
    if (p.hasStatus<PlayerStatus::RAGE>()) push("Rage", p.getStatus<PlayerStatus::RAGE>());
    if (p.hasStatus<PlayerStatus::FLAME_BARRIER>()) push("Flame Barrier", p.getStatus<PlayerStatus::FLAME_BARRIER>());
    if (p.hasStatus<PlayerStatus::RUPTURE>()) push("Rupture", p.getStatus<PlayerStatus::RUPTURE>());
    if (p.hasStatus<PlayerStatus::BRUTALITY>()) push("Brutality", p.getStatus<PlayerStatus::BRUTALITY>());
    if (p.hasStatus<PlayerStatus::COMBUST>()) push("Combust", p.getStatus<PlayerStatus::COMBUST>());
    if (p.hasStatus<PlayerStatus::FIRE_BREATHING>()) push("Fire Breathing", p.getStatus<PlayerStatus::FIRE_BREATHING>());
    return out;
}

inline py::list monster_powers_list(const sts::Monster &m) {
    py::list out;
    auto push = [&](const char *id, int amt) {
        if (amt != 0) {
            py::dict d;
            d["id"] = id;
            d["amount"] = amt;
            out.append(d);
        }
    };
    push("Strength", m.strength);
    push("Vulnerable", m.vulnerable);
    push("Weak", m.weak);
    push("Artifact", m.artifact);
    push("Poison", m.poison);
    push("Metallicize", m.metallicize);
    push("Plated Armor", m.platedArmor);
    push("Regen", m.regen);
    if (m.hasStatus<sts::MS::THORNS>()) push("Thorns", m.getStatus<sts::MS::THORNS>());
    if (m.hasStatus<sts::MS::BEAT_OF_DEATH>()) push("BeatOfDeath", m.getStatus<sts::MS::BEAT_OF_DEATH>());
    if (m.hasStatus<sts::MS::CURIOSITY>()) push("Curiosity", m.getStatus<sts::MS::CURIOSITY>());
    if (m.hasStatus<sts::MS::INTANGIBLE>()) push("Intangible", m.getStatus<sts::MS::INTANGIBLE>());
    if (m.hasStatus<sts::MS::RITUAL>()) push("Ritual", m.getStatus<sts::MS::RITUAL>());
    if (m.id == sts::MonsterId::CORRUPT_HEART && m.uniquePower1 > 0) push("Invincible", m.uniquePower1);
    return out;
}

inline py::dict battle_snapshot(const sts::BattleContext &bc) {
    py::dict snap;
    snap["floor"] = bc.floorNum;
    snap["ascension"] = bc.ascension;
    snap["turn"] = bc.turn;
    snap["encounter"] = sts::monsterEncounterStrings[static_cast<int>(bc.encounter)];
    snap["is_boss"] = sts::isBossEncounter(bc.encounter);
    snap["outcome"] = static_cast<int>(bc.outcome);
    snap["input_state"] = static_cast<int>(bc.inputState);
    snap["is_card_select"] = (bc.inputState == sts::InputState::CARD_SELECT);

    py::dict player;
    player["current_hp"] = bc.player.curHp;
    player["max_hp"] = bc.player.maxHp;
    player["block"] = bc.player.block;
    player["energy"] = bc.player.energy;
    player["energy_per_turn"] = static_cast<int>(bc.player.energyPerTurn);
    player["cards_played_this_turn"] = static_cast<int>(bc.player.cardsPlayedThisTurn);
    player["powers"] = player_powers_list(bc.player);
    snap["player"] = player;

    py::list hand;
    for (int i = 0; i < bc.cards.cardsInHand; ++i) {
        hand.append(card_instance_to_dict(bc.cards.hand[i], bc));
    }
    snap["hand"] = hand;

    py::dict piles;
    piles["draw_pile"] = static_cast<int>(bc.cards.drawPile.size());
    piles["discard_pile"] = static_cast<int>(bc.cards.discardPile.size());
    piles["exhaust_pile"] = static_cast<int>(bc.cards.exhaustPile.size());
    snap["pile_sizes"] = piles;

    py::list monsters;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        py::dict md;
        md["id"] = (m.id == sts::MonsterId::CORRUPT_HEART) ? "CorruptHeart" : sts::monsterIdStrings[static_cast<int>(m.id)];
        md["name"] = m.getName();
        md["current_hp"] = m.curHp;
        md["max_hp"] = m.maxHp;
        md["block"] = m.block;
        md["is_gone"] = m.isDeadOrEscaped();
        md["half_dead"] = m.halfDead;
        md["targetable"] = m.isTargetable();
        if (m.isTargetable() && m.isAttacking()) {
            auto dinfo = m.getMoveBaseDamage(bc);
            md["intent"] = "ATTACK";
            md["move_adjusted_damage"] = m.calculateDamageToPlayer(bc, dinfo.damage);
            md["move_hits"] = std::max(1, dinfo.attackCount);
        } else {
            md["intent"] = "NONE";
            md["move_adjusted_damage"] = -1;
            md["move_hits"] = 0;
        }
        md["powers"] = monster_powers_list(m);
        monsters.append(md);
    }
    snap["monsters"] = monsters;

    py::list potions;
    for (int i = 0; i < bc.potionCapacity; ++i) {
        const auto p = bc.potions[i];
        const bool empty = (p == sts::Potion::EMPTY_POTION_SLOT || p == sts::Potion::INVALID);
        py::dict pd;
        pd["id"] = empty ? "Potion Slot" : sts::potionIds[static_cast<int>(p)];
        pd["name"] = empty ? "Potion Slot" : sts::getPotionName(p);
        pd["can_use"] = !empty && (p != sts::Potion::FAIRY_POTION);
        pd["requires_target"] = !empty && sts::potionRequiresTarget(p);
        potions.append(pd);
    }
    snap["potions"] = potions;

    // Enumerate exact legal battle actions using BattleScumSearcher2
    py::list actions;
    if (bc.outcome == sts::Outcome::UNDECIDED) {
        sts::search::BattleScumSearcher2 enumerator(bc);
        sts::search::BattleScumSearcher2::Node node;
        enumerator.enumerateActionsForNode(node, bc);
        for (const auto &edge : node.edges) {
            const auto &a = edge.action;
            py::dict ad;
            ad["bits"] = a.bits;
            const auto atype = a.getActionType();
            ad["type"] = static_cast<int>(atype);
            if (atype == sts::search::ActionType::CARD) {
                ad["action"] = "play_card";
                ad["index"] = a.getSourceIdx();
                if (a.getSourceIdx() >= 0 && a.getSourceIdx() < bc.cards.cardsInHand && bc.cards.hand[a.getSourceIdx()].requiresTarget()) {
                    ad["target"] = a.getTargetIdx();
                }
            } else if (atype == sts::search::ActionType::POTION) {
                ad["action"] = "use_potion";
                const int pIdx = a.getSourceIdx();
                ad["index"] = pIdx;
                if (pIdx >= 0 && pIdx < bc.potionCapacity && sts::potionRequiresTarget(bc.potions[pIdx])) {
                    const int tgt = a.getTargetIdx();
                    if (tgt >= 0) {
                        ad["target"] = tgt;
                    }
                }
            } else if (atype == sts::search::ActionType::END_TURN) {
                ad["action"] = "end_turn";
            } else {
                ad["action"] = "select";
                ad["index"] = a.getSelectIdx();
            }
            actions.append(ad);
        }
    }
    snap["actions"] = actions;
    return snap;
}

struct BattleSession {
    sts::BattleContext bc;
    bool exited = false;

    explicit BattleSession(const sts::GameContext &gc) {
        bc.player.cc = gc.cc;
        bc.init(gc);
    }

    bool is_over() const {
        return bc.outcome != sts::Outcome::UNDECIDED;
    }

    int outcome() const {
        return static_cast<int>(bc.outcome);
    }

    py::dict snapshot() const {
        return battle_snapshot(bc);
    }

    void step(std::uint32_t bits) {
        if (bc.outcome != sts::Outcome::UNDECIDED) {
            return;
        }
        sts::search::Action(bits).execute(bc);
    }

    void exit_to(sts::GameContext &gc) {
        if (!exited) {
            if (bc.outcome == sts::Outcome::UNDECIDED) {
                bc.outcome = sts::Outcome::PLAYER_LOSS;
                bc.player.curHp = 0;
            }
            bc.exitBattle(gc);
            exited = true;
        }
    }
};

template <typename AgentClass, typename GcClass>
void register_rl_bindings(py::module_ &m, AgentClass &agent, GcClass &gameContext) {
    py::class_<BattleSession>(m, "BattleSession")
        .def(py::init<const sts::GameContext &>())
        .def("is_over", &BattleSession::is_over)
        .def("outcome", &BattleSession::outcome)
        .def("snapshot", &BattleSession::snapshot)
        .def("step", &BattleSession::step)
        .def("exit_to", &BattleSession::exit_to);

    agent.def("play_battle", [](sts::search::ScumSearchAgent2 &self, sts::GameContext &gc) {
        if (gc.outcome != sts::GameOutcome::UNDECIDED || gc.screenState != sts::ScreenState::BATTLE) {
            return;
        }
        py::gil_scoped_release release;
        sts::BattleContext bc;
        bc.player.cc = gc.cc;
        bc.init(gc);
        self.playoutBattle(bc);
        bc.exitBattle(gc);
    }, "Run MCTS combat search (releasing GIL for multi-threaded GPU Batched MCTS) and return control to Python.");

    agent.def("play_battle_trace", [](sts::search::ScumSearchAgent2 &self, sts::GameContext &gc) {
        py::list trace;
        if (gc.outcome != sts::GameOutcome::UNDECIDED || gc.screenState != sts::ScreenState::BATTLE) {
            return trace;
        }
        sts::BattleContext bc;
        bc.player.cc = gc.cc;
        bc.init(gc);
        std::vector<sts::search::Action> bestActions;
        int bestOutcomePlayerHp = -1;
        while (bc.outcome == sts::Outcome::UNDECIDED) {
            const std::int64_t simCount = sts::isBossEncounter(bc.encounter)
                ? static_cast<std::int64_t>(self.bossSimulationMultiplier * self.simulationCountBase)
                : static_cast<std::int64_t>(self.simulationCountBase);
            sts::search::BattleScumSearcher2 searcher(bc);
            searcher.search(simCount);
            if (searcher.outcomePlayerHp > bestOutcomePlayerHp) {
                bestActions = std::vector<sts::search::Action>(
                    searcher.bestActionSequence.rbegin(),
                    searcher.bestActionSequence.rend()
                );
                bestOutcomePlayerHp = searcher.outcomePlayerHp;
            }
            if (bestOutcomePlayerHp > 0) {
                for (int i = 0; i < self.stepsWithSolution && !bestActions.empty() && bc.outcome == sts::Outcome::UNDECIDED; ++i) {
                    auto act = bestActions.back();
                    bestActions.pop_back();
                    if (bc.inputState == sts::InputState::PLAYER_NORMAL) {
                        py::dict row;
                        row["snapshot"] = battle_snapshot(bc);
                        row["chosen_bits"] = act.bits;
                        trace.append(row);
                    }
                    act.execute(bc);
                }
            } else {
                const sts::search::BattleScumSearcher2::Node *curNode = &searcher.root;
                for (int i = 0; i < self.stepsNoSolution && bc.outcome == sts::Outcome::UNDECIDED; ++i) {
                    std::int64_t maxSims = -1;
                    const sts::search::BattleScumSearcher2::Edge *maxEdge = nullptr;
                    for (const auto &edge : curNode->edges) {
                        if (edge.node.simulationCount > maxSims) {
                            maxSims = edge.node.simulationCount;
                            maxEdge = &edge;
                        }
                    }
                    if (maxEdge == nullptr) {
                        break;
                    }
                    if (bc.inputState == sts::InputState::PLAYER_NORMAL) {
                        py::dict row;
                        row["snapshot"] = battle_snapshot(bc);
                        row["chosen_bits"] = maxEdge->action.bits;
                        trace.append(row);
                    }
                    maxEdge->action.execute(bc);
                    curNode = &maxEdge->node;
                }
            }
        }
        bc.exitBattle(gc);
        return trace;
    }, "Run MCTS combat search on the current battle and return expert (snapshot, chosen_bits) pairs.");

    m.def("gpu_broker_start", []() {
        sts::search::GpuBatchBroker::global().start();
    }, "Enable C++ Virtual-Loss Batched GPU MCTS broker.");

    m.def("gpu_broker_stop", []() {
        sts::search::GpuBatchBroker::global().stop();
    }, "Disable C++ GPU MCTS broker and wake any waiting worker threads.");

    m.def("gpu_broker_is_active", []() {
        return sts::search::GpuBatchBroker::global().isActive();
    }, "Return whether the C++ GPU MCTS broker is currently active.");

    m.def("gpu_broker_poll_batch", [](int maxBatch, int targetBatch, double maxWaitMs) -> py::tuple {
        std::vector<std::int32_t> intsBuf;
        std::vector<float> floatsBuf;
        int rows = 0;
        std::uint64_t tok = 0;
        {
            py::gil_scoped_release release;
            tok = sts::search::GpuBatchBroker::global().pollBatch(
                maxBatch, targetBatch, maxWaitMs, intsBuf, floatsBuf, rows);
        }
        if (tok == 0 || rows == 0) {
            return py::make_tuple(
                std::uint64_t(0),
                py::array_t<std::int32_t>(py::array::ShapeContainer{0, sts::search::GpuPackedSchema::INT_ROW_DIM}),
                py::array_t<float>(py::array::ShapeContainer{0, sts::search::GpuPackedSchema::FLOAT_ROW_DIM}));
        }
        py::array_t<std::int32_t> intsArr(py::array::ShapeContainer{rows, sts::search::GpuPackedSchema::INT_ROW_DIM});
        py::array_t<float> floatsArr(py::array::ShapeContainer{rows, sts::search::GpuPackedSchema::FLOAT_ROW_DIM});
        std::memcpy(intsArr.mutable_data(), intsBuf.data(), intsBuf.size() * sizeof(std::int32_t));
        std::memcpy(floatsArr.mutable_data(), floatsBuf.data(), floatsBuf.size() * sizeof(float));
        return py::make_tuple(tok, intsArr, floatsArr);
    }, py::arg("max_batch") = 256, py::arg("target_batch") = 128, py::arg("max_wait_ms") = 0.35,
       "Poll a coalesced batch of MCTS leaf nodes for RTX 4060 FP16 evaluation.");

    m.def("gpu_broker_complete_batch", [](std::uint64_t token, py::array_t<float, py::array::c_style | py::array::forcecast> outArr) {
        auto info = outArr.request();
        const int rows = (info.ndim >= 1) ? static_cast<int>(info.shape[0]) : 0;
        const float *ptr = (rows > 0) ? static_cast<const float *>(info.ptr) : nullptr;
        {
            py::gil_scoped_release release;
            sts::search::GpuBatchBroker::global().completeBatch(token, ptr, rows);
        }
    }, "Return RTX 4060 batch outputs to waiting C++ MCTS worker threads.");

    agent.def("play_battle_gpu_data", [](sts::search::ScumSearchAgent2 &self, sts::GameContext &gc, int maxNodes) {
        struct GpuRawSample {
            std::array<std::int32_t, sts::search::GpuPackedSchema::INT_ROW_DIM> ints;
            std::array<float, sts::search::GpuPackedSchema::FLOAT_ROW_DIM> floats;
            std::array<float, sts::search::GpuPackedSchema::MAX_ACTIONS> pi;
        };
        std::vector<GpuRawSample> rawSamples;
        bool won = false;
        float fightZ = 0.0f;

        if (gc.outcome == sts::GameOutcome::UNDECIDED && gc.screenState == sts::ScreenState::BATTLE) {
            py::gil_scoped_release release;
            sts::BattleContext bc;
            bc.player.cc = gc.cc;
            bc.init(gc);

            std::vector<sts::search::Action> bestActions;
            int bestOutcomePlayerHp = -1;
            int bestOutcomePotions = -1;
            double bestOutcomeValue = -1e18;
            const int startHp = bc.player.curHp;
            const int startPotions = bc.potionCount;
            const bool isHeart = bc.encounter == sts::MonsterEncounter::THE_HEART;
            const bool isShieldSpear = bc.encounter == sts::MonsterEncounter::SHIELD_AND_SPEAR;
            const bool isBoss = sts::isBossEncounter(bc.encounter);
            const bool isElite = sts::search::CombatNN::isEliteEncounterNN(bc.encounter);
            const int targetMaxNodes = (isHeart || isShieldSpear || isBoss) ? (maxNodes * 2)
                                     : isElite ? maxNodes
                                     : std::max(4, maxNodes / 2);
            std::vector<sts::search::Action> rootActs;
            int searchIter = 0;

            while (bc.outcome == sts::Outcome::UNDECIDED && ++searchIter < 400) {
                if (bestActions.empty()) {
                    bestOutcomePlayerHp = -1;
                    bestOutcomePotions = -1;
                    bestOutcomeValue = -1e18;
                }
                if (!isHeart && !isShieldSpear && !isBoss && !isElite && !bestActions.empty() &&
                    bestOutcomePlayerHp >= startHp && bestOutcomePotions >= startPotions &&
                    static_cast<int>(rawSamples.size()) >= 2) {
                    while (!bestActions.empty() && bc.outcome == sts::Outcome::UNDECIDED) {
                        auto act = bestActions.back();
                        bestActions.pop_back();
                        act.execute(bc);
                    }
                    continue;
                }
                double mult = 1.0;
                if (isHeart) mult = std::max(10.0, self.bossSimulationMultiplier * 2.5);
                else if (isShieldSpear) mult = std::max(6.0, self.bossSimulationMultiplier * 1.5);
                else if (isBoss) mult = (bc.floorNum >= 50) ? std::max(6.0, self.bossSimulationMultiplier * 1.5) : self.bossSimulationMultiplier;
                else if (isElite) mult = std::max(2.5, self.bossSimulationMultiplier * 0.625);
                const std::int64_t simCount = static_cast<std::int64_t>(mult * self.simulationCountBase);

                sts::search::BattleScumSearcher2 searcher(bc);
                searcher.search(simCount);

                if (searcher.outcomePlayerHp > 0 && !searcher.bestActionSequence.empty() &&
                    (bestOutcomePlayerHp <= 0 || searcher.bestActionValue > bestOutcomeValue)) {
                    bestActions = std::vector<sts::search::Action>(
                        searcher.bestActionSequence.rbegin(),
                        searcher.bestActionSequence.rend());
                    bestOutcomePlayerHp = searcher.outcomePlayerHp;
                    bestOutcomePotions = searcher.outcomeEndPotions;
                    bestOutcomeValue = searcher.bestActionValue;
                }

                if (static_cast<int>(rawSamples.size()) < targetMaxNodes &&
                    bc.inputState == sts::InputState::PLAYER_NORMAL &&
                    searcher.root.edges.size() >= 2 &&
                    searcher.root.simulationCount >= 20) {
                    GpuRawSample smp;
                    smp.pi.fill(0.0f);
                    rootActs.clear();
                    for (const auto &e : searcher.root.edges) rootActs.push_back(e.action);
                    sts::search::extractGpuPackedRow(bc, rootActs, smp.ints.data(), smp.floats.data());

                    const int k = std::min<int>(static_cast<int>(searcher.root.edges.size()), sts::search::GpuPackedSchema::MAX_ACTIONS);
                    double visitSum = 0.0;
                    int bestEdgeIdx = 0;
                    double bestEdgeVal = -1e18;
                    const bool hasSol = (bestOutcomePlayerHp > 0 && !bestActions.empty());
                    const sts::search::Action solAct = hasSol ? bestActions.back() : sts::search::Action();
                    int solEdgeIdx = -1;
                    for (int i = 0; i < k; ++i) {
                        const auto &edge = searcher.root.edges[i];
                        visitSum += static_cast<double>(std::max<std::int64_t>(0, edge.node.simulationCount));
                        if (edge.node.simulationCount > 0 && edge.node.maxEvaluation > bestEdgeVal) {
                            bestEdgeVal = edge.node.maxEvaluation;
                            bestEdgeIdx = i;
                        }
                        if (hasSol && edge.action == solAct) solEdgeIdx = i;
                    }
                    const int targetIdx = (solEdgeIdx >= 0) ? solEdgeIdx : bestEdgeIdx;
                    for (int i = 0; i < k; ++i) {
                        const double v = static_cast<double>(std::max<std::int64_t>(0, searcher.root.edges[i].node.simulationCount));
                        const double vp = visitSum > 0.0 ? (v / visitSum) : (1.0 / static_cast<double>(k));
                        smp.pi[i] = static_cast<float>(0.55 * vp + ((i == targetIdx) ? 0.45 : 0.0));
                    }
                    rawSamples.push_back(std::move(smp));
                }

                if (bestOutcomePlayerHp > 0 && !bestActions.empty()) {
                    const int maxSteps = isHeart ? std::min(3, self.stepsWithSolution)
                                       : (isShieldSpear || (isBoss && bc.floorNum >= 50)) ? std::min(4, self.stepsWithSolution)
                                       : (isBoss || isElite) ? std::min(6, self.stepsWithSolution)
                                       : self.stepsWithSolution;
                    for (int i = 0; i < maxSteps && !bestActions.empty() && bc.outcome == sts::Outcome::UNDECIDED; ++i) {
                        auto act = bestActions.back();
                        bestActions.pop_back();
                        act.execute(bc);
                    }
                } else {
                    const int oldSteps = self.stepsNoSolution;
                    if (isHeart || isShieldSpear || isBoss) self.stepsNoSolution = 1;
                    self.stepThroughSearchTree(bc, searcher);
                    self.stepsNoSolution = oldSteps;
                }
            }

            won = (bc.outcome == sts::Outcome::PLAYER_VICTORY);
            if (won) {
                int postHp = bc.player.curHp;
                if (bc.player.hasRelic<sts::RelicId::BURNING_BLOOD>()) postHp = std::min(bc.player.maxHp, postHp + 6);
                if (bc.player.hasRelic<sts::RelicId::BLACK_BLOOD>()) postHp = std::min(bc.player.maxHp, postHp + 12);
                if (bc.player.hasRelic<sts::RelicId::MEAT_ON_THE_BONE>() && postHp <= bc.player.maxHp / 2) postHp = std::min(bc.player.maxHp, postHp + 12);
                const float hpFrac = std::clamp(static_cast<float>(postHp) / std::max(1, bc.player.maxHp), 0.0f, 1.0f);
                const float potBonus = (bc.potionCount >= startPotions) ? 0.12f : 0.0f;
                fightZ = std::clamp(0.40f + 0.48f * hpFrac + potBonus, 0.0f, 1.0f);
            }
            bc.exitBattle(gc);
        }

        const int n = static_cast<int>(rawSamples.size());
        py::array_t<std::int32_t> intsArr(py::array::ShapeContainer{n, sts::search::GpuPackedSchema::INT_ROW_DIM});
        py::array_t<float> floatsArr(py::array::ShapeContainer{n, sts::search::GpuPackedSchema::FLOAT_ROW_DIM});
        py::array_t<float> piArr(py::array::ShapeContainer{n, sts::search::GpuPackedSchema::MAX_ACTIONS});
        for (int i = 0; i < n; ++i) {
            std::memcpy(intsArr.mutable_data(i, 0), rawSamples[i].ints.data(), sizeof(std::int32_t) * sts::search::GpuPackedSchema::INT_ROW_DIM);
            std::memcpy(floatsArr.mutable_data(i, 0), rawSamples[i].floats.data(), sizeof(float) * sts::search::GpuPackedSchema::FLOAT_ROW_DIM);
            std::memcpy(piArr.mutable_data(i, 0), rawSamples[i].pi.data(), sizeof(float) * sts::search::GpuPackedSchema::MAX_ACTIONS);
        }
        py::dict out;
        out["won"] = won;
        out["z_fight"] = fightZ;
        out["ints"] = intsArr;
        out["floats"] = floatsArr;
        out["pi"] = piArr;
        return out;
    }, py::arg("gc"), py::arg("max_nodes") = 12,
       "Run MCTS battle search (releasing GIL) and return packed numpy arrays for RTX 4060 GpuCombatNet training.");

    m.def("load_combat_nn", [](const std::string &path) {
        return sts::search::CombatNN::globalInstance().loadFromFile(path);
    }, "Load binary CombatPuctNet + RunWinNet weights into C++ BattleScumSearcher2.");

    m.def("load_combat_nn_bytes", [](py::bytes buf) {
        std::string s = buf;
        return sts::search::CombatNN::globalInstance().loadFromBuffer(s.data(), s.size());
    }, "Load binary CombatPuctNet + RunWinNet weights from raw bytes (Unicode-path safe).");

    m.def("combat_nn_status", []() {
        const auto &nn = sts::search::CombatNN::globalInstance();
        py::dict d;
        d["has_combat_net"] = nn.hasCombatNet;
        d["has_run_net"] = nn.hasRunNet;
        return d;
    }, "Return whether C++ CombatNN policy/value and run-win networks are loaded.");

    agent.def("play_battle_puct_data", [](sts::search::ScumSearchAgent2 &self, sts::GameContext &gc, int maxNodes) {
        py::dict out;
        py::list nodes;
        out["won"] = false;
        out["post_r"] = py::list();
        out["nodes"] = nodes;
        if (gc.outcome != sts::GameOutcome::UNDECIDED || gc.screenState != sts::ScreenState::BATTLE) {
            return out;
        }
        sts::BattleContext bc;
        bc.player.cc = gc.cc;
        bc.init(gc);

        std::vector<sts::search::Action> bestActions;
        int bestOutcomePlayerHp = -1;
        int bestOutcomePotions = -1;
        double bestOutcomeValue = -1e18;
        const int startHp = bc.player.curHp;
        const int startPotions = bc.potionCount;
        const bool isHeart = bc.encounter == sts::MonsterEncounter::THE_HEART;
        const bool isShieldSpear = bc.encounter == sts::MonsterEncounter::SHIELD_AND_SPEAR;
        const bool isBoss = sts::isBossEncounter(bc.encounter);
        const bool isElite = sts::search::CombatNN::isEliteEncounterNN(bc.encounter);
        const int targetMaxNodes = (isHeart || isShieldSpear || isBoss) ? (maxNodes * 2)
                                 : isElite ? maxNodes
                                 : std::max(4, maxNodes / 2);

        struct RawNodeSample {
            std::array<float, sts::search::CombatNN::G_DIM> g;
            std::vector<std::array<float, sts::search::CombatNN::A_DIM>> a;
            std::vector<float> pi;
        };
        std::vector<RawNodeSample> rawSamples;
        int searchIter = 0;

        while (bc.outcome == sts::Outcome::UNDECIDED && ++searchIter < 400) {
            if (bestActions.empty()) {
                bestOutcomePlayerHp = -1;
                bestOutcomePotions = -1;
                bestOutcomeValue = -1e18;
            }
            if (!isHeart && !isShieldSpear && !isBoss && !isElite && !bestActions.empty() &&
                bestOutcomePlayerHp >= startHp && bestOutcomePotions >= startPotions &&
                static_cast<int>(rawSamples.size()) >= 2) {
                while (!bestActions.empty() && bc.outcome == sts::Outcome::UNDECIDED) {
                    auto act = bestActions.back();
                    bestActions.pop_back();
                    act.execute(bc);
                }
                continue;
            }
            double mult = 1.0;
            if (isHeart) mult = std::max(8.0, self.bossSimulationMultiplier * 2.0);
            else if (isShieldSpear) mult = std::max(5.0, self.bossSimulationMultiplier * 1.25);
            else if (isBoss) mult = self.bossSimulationMultiplier;
            else if (isElite) mult = std::max(2.0, self.bossSimulationMultiplier * 0.5);
            const std::int64_t simCount = static_cast<std::int64_t>(mult * self.simulationCountBase);

            sts::search::BattleScumSearcher2 searcher(bc);
            searcher.search(simCount);

            if (searcher.outcomePlayerHp > 0 && !searcher.bestActionSequence.empty() &&
                (bestOutcomePlayerHp <= 0 || searcher.bestActionValue > bestOutcomeValue)) {
                bestActions = std::vector<sts::search::Action>(
                    searcher.bestActionSequence.rbegin(),
                    searcher.bestActionSequence.rend()
                );
                bestOutcomePlayerHp = searcher.outcomePlayerHp;
                bestOutcomePotions = searcher.outcomeEndPotions;
                bestOutcomeValue = searcher.bestActionValue;
            }

            // Record AlphaZero training target from MCTS root when in PLAYER_NORMAL with >= 2 legal actions!
            if (static_cast<int>(rawSamples.size()) < targetMaxNodes &&
                bc.inputState == sts::InputState::PLAYER_NORMAL &&
                searcher.root.edges.size() >= 2 &&
                searcher.root.simulationCount >= 20) {
                RawNodeSample smp;
                sts::search::CombatNN::extractGlobalFeatures(bc, smp.g);
                const std::size_t k = searcher.root.edges.size();
                smp.a.resize(k);
                smp.pi.assign(k, 0.0f);

                double visitSum = 0.0;
                int bestEdgeIdx = 0;
                double bestEdgeVal = -1e18;
                const bool hasSol = (bestOutcomePlayerHp > 0 && !bestActions.empty());
                const sts::search::Action solAct = hasSol ? bestActions.back() : sts::search::Action();
                int solEdgeIdx = -1;

                for (std::size_t i = 0; i < k; ++i) {
                    const auto &edge = searcher.root.edges[i];
                    sts::search::CombatNN::extractActionFeatures(bc, edge.action, smp.a[i]);
                    const double v = static_cast<double>(std::max<std::int64_t>(0, edge.node.simulationCount));
                    visitSum += v;
                    if (edge.node.simulationCount > 0 && edge.node.maxEvaluation > bestEdgeVal) {
                        bestEdgeVal = edge.node.maxEvaluation;
                        bestEdgeIdx = static_cast<int>(i);
                    }
                    if (hasSol && edge.action == solAct) {
                        solEdgeIdx = static_cast<int>(i);
                    }
                }
                const int targetIdx = (solEdgeIdx >= 0) ? solEdgeIdx : bestEdgeIdx;
                for (std::size_t i = 0; i < k; ++i) {
                    const double v = static_cast<double>(std::max<std::int64_t>(0, searcher.root.edges[i].node.simulationCount));
                    const double vp = visitSum > 0.0 ? (v / visitSum) : (1.0 / static_cast<double>(k));
                    smp.pi[i] = static_cast<float>(0.55 * vp + ((static_cast<int>(i) == targetIdx) ? 0.45 : 0.0));
                }
                rawSamples.push_back(std::move(smp));
            }

            if (bestOutcomePlayerHp > 0 && !bestActions.empty()) {
                const int maxSteps = (isHeart || isShieldSpear) ? std::min(4, self.stepsWithSolution)
                                   : (isBoss || isElite) ? std::min(6, self.stepsWithSolution)
                                   : self.stepsWithSolution;
                for (int i = 0; i < maxSteps && !bestActions.empty() && bc.outcome == sts::Outcome::UNDECIDED; ++i) {
                    auto act = bestActions.back();
                    bestActions.pop_back();
                    act.execute(bc);
                }
            } else {
                const int oldSteps = self.stepsNoSolution;
                if (isHeart || isShieldSpear || isBoss) self.stepsNoSolution = 1;
                self.stepThroughSearchTree(bc, searcher);
                self.stepsNoSolution = oldSteps;
            }
        }

        const bool won = (bc.outcome == sts::Outcome::PLAYER_VICTORY);
        out["won"] = won;
        float fightZ = 0.0f;
        if (won) {
            int postHp = bc.player.curHp;
            if (bc.player.hasRelic<sts::RelicId::BURNING_BLOOD>()) postHp = std::min(bc.player.maxHp, postHp + 6);
            if (bc.player.hasRelic<sts::RelicId::BLACK_BLOOD>()) postHp = std::min(bc.player.maxHp, postHp + 12);
            if (bc.player.hasRelic<sts::RelicId::MEAT_ON_THE_BONE>() && postHp <= bc.player.maxHp / 2) postHp = std::min(bc.player.maxHp, postHp + 12);
            const float hpFrac = std::clamp(static_cast<float>(postHp) / std::max(1, bc.player.maxHp), 0.0f, 1.0f);
            const float potBonus = (bc.potionCount >= startPotions) ? 0.12f : 0.0f;
            fightZ = std::clamp(0.40f + 0.48f * hpFrac + potBonus, 0.0f, 1.0f);
            std::array<float, sts::search::CombatNN::R_DIM> rf;
            sts::search::CombatNN::extractPostBattleRunFeatures(bc, rf);
            py::list rList;
            for (float v : rf) rList.append(v);
            out["post_r"] = rList;
        }
        for (const auto &smp : rawSamples) {
            py::dict row;
            py::list gList;
            for (float v : smp.g) gList.append(v);
            py::list aList;
            for (const auto &av : smp.a) {
                py::list one;
                for (float v : av) one.append(v);
                aList.append(one);
            }
            py::list piList;
            for (float v : smp.pi) piList.append(v);
            row["g"] = gList;
            row["a"] = aList;
            row["pi"] = piList;
            row["z"] = fightZ;
            nodes.append(row);
        }
        bc.exitBattle(gc);
        return out;
    }, py::arg("gc"), py::arg("max_nodes") = 12,
       "Run MCTS battle search and return AlphaZero PUCT training nodes + post-battle run features.");

    gameContext.def("rl_snapshot", &rl_snapshot, "Return structured out-of-combat snapshot and legal actions.");
    gameContext.def("rl_execute_action", [](sts::GameContext &gc, std::uint32_t bits) {
        sts::search::GameAction(bits).execute(gc);
    }, "Execute an encoded sts::search::GameAction on this GameContext.");
    gameContext.def("rl_drink_potion", [](sts::GameContext &gc, int idx) {
        if (idx >= 0 && idx < gc.potionCapacity &&
            gc.potions[idx] != sts::Potion::EMPTY_POTION_SLOT &&
            gc.potions[idx] != sts::Potion::INVALID) {
            gc.drinkPotionAtIdx(idx);
        }
    }, "Drink an out-of-combat potion (Fruit Juice / Blood Potion / Entropic Brew) by slot index.");
    gameContext.def("rl_discard_potion", [](sts::GameContext &gc, int idx) {
        if (idx >= 0 && idx < gc.potionCapacity &&
            gc.potions[idx] != sts::Potion::EMPTY_POTION_SLOT &&
            gc.potions[idx] != sts::Potion::INVALID) {
            gc.discardPotionAtIdx(idx);
        }
    }, "Discard an out-of-combat potion by slot index so a stronger potion can be claimed.");
}

} // namespace sts_rl
