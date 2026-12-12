//
// Created by keega on 9/18/2021.
//

#include "sim/search/BattleScumSearcher2.h"
#include "sim/search/ExpertKnowledge.h"

#include <utility>
#include <string>
#include <memory>

using namespace sts;

thread_local std::int64_t simulationIdx = 0; // for debugging (thread-safe across 16 C++ GPU MCTS threads!)

namespace sts::search {
    thread_local search::BattleScumSearcher2 *g_debug_scum_search;
}



search::BattleScumSearcher2::BattleScumSearcher2(const BattleContext &bc, search::EvalFnc _evalFnc)
    : rootState(new BattleContext(bc)), tt(TT_SIZE), evalFnc(std::move(_evalFnc)),
      randGen(bc.seed + bc.floorNum * 131 + bc.turn * 17 + bc.player.cardsPlayedThisTurn) {
}

static inline std::uint64_t mix64(std::uint64_t h, std::uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

std::uint64_t search::BattleScumSearcher2::hashBattleState(const BattleContext &bc) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    h = mix64(h, static_cast<std::uint64_t>(bc.turn));
    h = mix64(h, static_cast<std::uint64_t>(bc.inputState));
    h = mix64(h, static_cast<std::uint64_t>(bc.potionCount));
    for (int i = 0; i < bc.potionCapacity; ++i) {
        h = mix64(h, static_cast<std::uint64_t>(bc.potions[i]));
    }
    const auto &p = bc.player;
    h = mix64(h, static_cast<std::uint64_t>(p.curHp) | (static_cast<std::uint64_t>(p.block) << 16) | (static_cast<std::uint64_t>(p.energy) << 32));
    h = mix64(h, static_cast<std::uint64_t>(p.strength & 0xFFFF) | (static_cast<std::uint64_t>(p.dexterity & 0xFFFF) << 16) | (static_cast<std::uint64_t>(p.artifact & 0xFF) << 32));
    h = mix64(h, p.statusBits0);
    h = mix64(h, p.statusBits1);
    h = mix64(h, static_cast<std::uint64_t>(p.cardsPlayedThisTurn) | (static_cast<std::uint64_t>(p.attacksPlayedThisTurn) << 16) |
                 (static_cast<std::uint64_t>(p.penNibCounter & 0xFF) << 32) | (static_cast<std::uint64_t>(p.nunchakuCounter & 0xFF) << 40) |
                 (static_cast<std::uint64_t>(p.inkBottleCounter & 0xFF) << 48) | (static_cast<std::uint64_t>(p.incenseBurnerCounter & 0xFF) << 56));
    // Include RNG counters so transpositions are 100% deterministic equivalents!
    h = mix64(h, static_cast<std::uint64_t>(bc.aiRng.counter) | (static_cast<std::uint64_t>(bc.cardRandomRng.counter) << 16) |
                 (static_cast<std::uint64_t>(bc.shuffleRng.counter) << 32) | (static_cast<std::uint64_t>(bc.miscRng.counter) << 48));
    // Order-independent multiset hash for hand + pile sizes
    std::uint64_t handSum = 0;
    std::uint64_t handXor = 0;
    for (int i = 0; i < bc.cards.cardsInHand; ++i) {
        const auto &c = bc.cards.hand[i];
        std::uint64_t ch = mix64(static_cast<std::uint64_t>(c.id),
                                 static_cast<std::uint64_t>(c.getUpgradeCount()) |
                                 (static_cast<std::uint64_t>(c.costForTurn & 0xFF) << 8) |
                                 (static_cast<std::uint64_t>(c.freeToPlayOnce ? 1 : 0) << 16) |
                                 (static_cast<std::uint64_t>(c.specialData & 0xFFFF) << 24));
        handSum += ch;
        handXor ^= ch;
    }
    h = mix64(h, handSum);
    h = mix64(h, handXor);
    h = mix64(h, static_cast<std::uint64_t>(bc.cards.cardsInHand) |
                 (static_cast<std::uint64_t>(bc.cards.drawPile.size()) << 12) |
                 (static_cast<std::uint64_t>(bc.cards.discardPile.size()) << 24) |
                 (static_cast<std::uint64_t>(bc.cards.exhaustPile.size()) << 36));
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.isAlive()) {
            h = mix64(h, 0xdead0000ULL | i);
            continue;
        }
        h = mix64(h, static_cast<std::uint64_t>(m.curHp) | (static_cast<std::uint64_t>(m.block) << 16) |
                     (static_cast<std::uint64_t>(m.strength & 0xFF) << 32) | (static_cast<std::uint64_t>(m.vulnerable & 0xFF) << 40) |
                     (static_cast<std::uint64_t>(m.weak & 0xFF) << 48) | (static_cast<std::uint64_t>(m.uniquePower1 & 0xFF) << 56));
    }
    return h ? h : 1ULL;
}

const search::BattleScumSearcher2::TTEntry* search::BattleScumSearcher2::ttLookup(std::uint64_t key) const {
    if (key == 0) {
        return nullptr;
    }
    const auto &e = tt[key & TT_MASK];
    return (e.key == key && e.visits > 0) ? &e : nullptr;
}

void search::BattleScumSearcher2::ttUpdate(std::uint64_t key, double eval) {
    if (key == 0) {
        return;
    }
    auto &e = tt[key & TT_MASK];
    if (e.key == key) {
        ++e.visits;
        e.evalSum += eval;
        if (eval > e.maxEval) {
            e.maxEval = eval;
        }
    } else if (e.visits == 0 || eval > e.maxEval) {
        e.key = key;
        e.visits = 1;
        e.evalSum = eval;
        e.maxEval = eval;
    }
}

void search::BattleScumSearcher2::search(int64_t simulations) {
    g_debug_scum_search = this;

    if (isTerminalState(*rootState)) {
        auto evaluation = evaluateEndState(*rootState);
        outcomePlayerHp = rootState->player.curHp;
        outcomeEndPotions = rootState->potionCount;
        bestActionSequence = {};

        root.evaluationSum = evaluation;
        root.maxEvaluation = evaluation;
        root.simulationCount = 1;
        return;
    }

    if (GpuBatchBroker::global().isActive()) {
        searchBatchedGpu(simulations, 16);
        return;
    }

    for (std::int64_t simCount = 0; simCount < simulations; ++simCount) {
        step();
    }
}

void search::BattleScumSearcher2::searchBatchedGpu(int64_t simulations, int batchSize) {
    struct PendingLeaf {
        std::vector<Node *> stack;
        std::vector<Action> actions;
        BattleContext state;
        Node *leaf = nullptr;
    };

    std::vector<PendingLeaf> pending;
    pending.reserve(static_cast<std::size_t>(batchSize));
    std::vector<std::int32_t> batchInts;
    std::vector<float> batchFloats;
    std::vector<float> batchOut;
    std::vector<Action> tmpActs;
    tmpActs.reserve(GpuPackedSchema::MAX_ACTIONS);

    auto revertVirtualLoss = [](const std::vector<Node *> &stk) {
        for (Node *n : stk) {
            if (n->virtualLoss > 0) --n->virtualLoss;
        }
    };

    // Step 0: Evaluate root node with RTX 4060 GPU immediately BEFORE batched descents
    // so sim 1..N never descend blindly through uniform un-evaluated root priors!
    if (root.edges.empty() && rootState->inputState == InputState::PLAYER_NORMAL) {
        ++simulationIdx;
        enumerateActionsForNode(root, *rootState, false);
        if (root.edges.size() > 1) {
            batchInts.resize(GpuPackedSchema::INT_ROW_DIM);
            batchFloats.resize(GpuPackedSchema::FLOAT_ROW_DIM);
            batchOut.resize(GpuPackedSchema::OUT_ROW_DIM);
            tmpActs.clear();
            for (const auto &e : root.edges) tmpActs.push_back(e.action);
            extractGpuPackedRow(*rootState, tmpActs, batchInts.data(), batchFloats.data());
            if (GpuBatchBroker::global().submitAndWait(batchInts.data(), batchFloats.data(), batchOut.data(), 1)) {
                const int k = std::min<int>(static_cast<int>(root.edges.size()), GpuPackedSchema::MAX_ACTIONS);
                float pSum = 0.0f;
                for (int i = 0; i < k; ++i) {
                    const float p = std::max(1e-5f, batchOut[i]);
                    root.edges[i].prior = p;
                    pSum += p;
                }
                if (pSum > 1e-6f) {
                    const float inv = 1.0f / pSum;
                    for (int i = 0; i < k; ++i) root.edges[i].prior *= inv;
                }
                root.nnValue = batchOut[GpuPackedSchema::MAX_ACTIONS];
                root.nnRunValue = batchOut[GpuPackedSchema::MAX_ACTIONS + 1];
            }
        }
    }

    std::int64_t simCount = 0;
    while (simCount < simulations) {
        pending.clear();
        batchInts.clear();
        batchFloats.clear();

        const int curBatch = static_cast<int>(std::min<std::int64_t>(batchSize, simulations - simCount));
        for (int b = 0; b < curBatch; ++b) {
            std::vector<Node *> stk = {&root};
            std::vector<Action> actStk;
            actStk.reserve(32);
            BattleContext curState = *rootState;
            ++root.virtualLoss;

            while (true) {
                auto &curNode = *stk.back();
                if (isTerminalState(curState)) {
                    revertVirtualLoss(stk);
                    updateFromPlayout(stk, actStk, curState);
                    ++simCount;
                    break;
                }
                const bool isLeaf = curNode.edges.empty();
                if (isLeaf) {
                    ++simulationIdx;
                    // Two-Tier Hierarchical GPU+CPU MCTS:
                    // Tier 1 (depth <= 3 OR hot branch parentVisits >= 8): RTX 4060 1M-param Card-Attention FiLM net.
                    // Tier 2 (deep 1-visit throwaway leaves): instant 10us C++ CombatNN + immediate playout!
                    const int depth = static_cast<int>(stk.size()) - 1;
                    const std::int64_t parentVisits = (stk.size() >= 2) ? stk[stk.size() - 2]->simulationCount : 999999;
                    const bool wantGpuTier = (curState.inputState == InputState::PLAYER_NORMAL && (depth <= 3 || parentVisits >= 8));
                    enumerateActionsForNode(curNode, curState, !wantGpuTier);
                    if (wantGpuTier && curNode.edges.size() > 1) {
                        const std::size_t rowIdx = pending.size();
                        batchInts.resize((rowIdx + 1) * GpuPackedSchema::INT_ROW_DIM);
                        batchFloats.resize((rowIdx + 1) * GpuPackedSchema::FLOAT_ROW_DIM);
                        tmpActs.clear();
                        for (const auto &e : curNode.edges) tmpActs.push_back(e.action);
                        extractGpuPackedRow(
                            curState,
                            tmpActs,
                            batchInts.data() + rowIdx * GpuPackedSchema::INT_ROW_DIM,
                            batchFloats.data() + rowIdx * GpuPackedSchema::FLOAT_ROW_DIM);
                        pending.push_back({std::move(stk), std::move(actStk), std::move(curState), &curNode});
                    } else {
                        const auto selectIdx = selectFirstActionForLeafNode(curNode);
                        auto &edgeTaken = curNode.edges[selectIdx];
                        edgeTaken.action.execute(curState);
                        if (edgeTaken.node.stateHash == 0 && !isTerminalState(curState)) {
                            edgeTaken.node.stateHash = hashBattleState(curState);
                        }
                        actStk.push_back(edgeTaken.action);
                        stk.push_back(&edgeTaken.node);
                        revertVirtualLoss(stk);
                        playoutRandom(curState, actStk);
                        updateFromPlayout(stk, actStk, curState);
                        ++simCount;
                    }
                    break;
                } else {
                    const auto selectIdx = selectBestEdgeToSearch(curNode);
                    auto &edgeTaken = curNode.edges[selectIdx];
                    edgeTaken.action.execute(curState);
                    if (edgeTaken.node.stateHash == 0 && !isTerminalState(curState)) {
                        edgeTaken.node.stateHash = hashBattleState(curState);
                    }
                    actStk.push_back(edgeTaken.action);
                    ++edgeTaken.node.virtualLoss;
                    stk.push_back(&edgeTaken.node);
                }
            }
        }

        if (!pending.empty()) {
            const int nPend = static_cast<int>(pending.size());
            batchOut.resize(static_cast<std::size_t>(nPend) * GpuPackedSchema::OUT_ROW_DIM);
            const bool gpuOk = GpuBatchBroker::global().submitAndWait(
                batchInts.data(), batchFloats.data(), batchOut.data(), nPend);

            for (int r = 0; r < nPend; ++r) {
                auto &item = pending[r];
                if (gpuOk) {
                    const float *rowOut = batchOut.data() + static_cast<std::size_t>(r) * GpuPackedSchema::OUT_ROW_DIM;
                    const int k = std::min<int>(static_cast<int>(item.leaf->edges.size()), GpuPackedSchema::MAX_ACTIONS);
                    float pSum = 0.0f;
                    for (int i = 0; i < k; ++i) {
                        const float p = std::max(1e-5f, rowOut[i]);
                        item.leaf->edges[i].prior = p;
                        pSum += p;
                    }
                    if (pSum > 1e-6f) {
                        const float inv = 1.0f / pSum;
                        for (int i = 0; i < k; ++i) item.leaf->edges[i].prior *= inv;
                    }
                    item.leaf->nnValue = rowOut[GpuPackedSchema::MAX_ACTIONS];
                    item.leaf->nnRunValue = rowOut[GpuPackedSchema::MAX_ACTIONS + 1];
                }
                const auto selectIdx = selectFirstActionForLeafNode(*item.leaf);
                auto &edgeTaken = item.leaf->edges[selectIdx];
                edgeTaken.action.execute(item.state);
                if (edgeTaken.node.stateHash == 0 && !isTerminalState(item.state)) {
                    edgeTaken.node.stateHash = hashBattleState(item.state);
                }
                item.actions.push_back(edgeTaken.action);
                item.stack.push_back(&edgeTaken.node);
                revertVirtualLoss(item.stack);
                playoutRandom(item.state, item.actions);
                updateFromPlayout(item.stack, item.actions, item.state);
                ++simCount;
            }
        }
    }
}

void search::BattleScumSearcher2::step() {
    searchStack = {&root};
    actionStack.clear();
    BattleContext curState;
    curState = *rootState;

    while (true) {
        auto &curNode = *searchStack.back();

        if (isTerminalState(curState)) {
            updateFromPlayout(searchStack, actionStack, curState);
            return;
        }

        const bool isLeaf = curNode.edges.empty();
        if (isLeaf) {

            ++simulationIdx;
            enumerateActionsForNode(curNode, curState, true);
            const auto selectIdx = selectFirstActionForLeafNode(curNode);
            auto &edgeTaken = curNode.edges[selectIdx];

            edgeTaken.action.execute(curState);
            if (edgeTaken.node.stateHash == 0 && !isTerminalState(curState)) {
                edgeTaken.node.stateHash = hashBattleState(curState);
            }

            actionStack.push_back(edgeTaken.action);
            searchStack.push_back(&edgeTaken.node);

            playoutRandom(curState, actionStack);
            updateFromPlayout(searchStack, actionStack, curState);
            return;

        } else {
            const auto selectIdx = selectBestEdgeToSearch(curNode);
            auto &edgeTaken = curNode.edges[selectIdx];

            edgeTaken.action.execute(curState);
            if (edgeTaken.node.stateHash == 0 && !isTerminalState(curState)) {
                edgeTaken.node.stateHash = hashBattleState(curState);
            }

            actionStack.push_back(edgeTaken.action);
            searchStack.push_back(&edgeTaken.node);
        }
    }
}

void search::BattleScumSearcher2::updateFromPlayout(const std::vector<Node *> &stack, const std::vector<Action> &actionStack, const BattleContext &endState) {
    double evaluation = evaluateEndState(endState);
    // On losing playouts, add a gentle tie-breaker from the deepest expanded node's neural fight-value
    // without overwhelming exact boss HP-chipping & survival progress.
    if (endState.outcome != Outcome::PLAYER_VICTORY) {
        for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
            if ((*it)->nnValue >= 0.0f) {
                evaluation += 4.0 * static_cast<double>((*it)->nnValue);
                break;
            }
        }
    }

    if (evaluation > bestActionValue) {
        bestActionSequence = actionStack;
        bestActionValue = evaluation;
        outcomePlayerHp = endState.player.curHp;
        outcomeEndPotions = endState.potionCount;
    }

    if (evaluation < minActionValue) {
        minActionValue = evaluation;
    }

    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
        auto &node = *(*it);
        ++node.simulationCount;
        node.evaluationSum += evaluation;
        if (evaluation > node.maxEvaluation) {
            node.maxEvaluation = evaluation;
        }
        if (node.stateHash != 0) {
            ttUpdate(node.stateHash, evaluation);
        }
    }
}

bool search::BattleScumSearcher2::isTerminalState(const BattleContext &bc) const { // maybe can optimize by making this evaluate directly if score cannot possibly be higher than best
    return bc.outcome != Outcome::UNDECIDED;
}

double search::BattleScumSearcher2::evaluateEdge(const search::BattleScumSearcher2::Node &parent, int edgeIdx) {

    const auto &edge = parent.edges[edgeIdx];
    const TTEntry *ttEntry = ttLookup(edge.node.stateHash);

    double qualityValue = 0.0;
    std::int64_t effVisits = edge.node.simulationCount;
    if (!bestActionSequence.empty() && edge.node.simulationCount > 0) {
        double maxE = edge.node.maxEvaluation;
        double avgE = edge.node.evaluationSum / edge.node.simulationCount;
        if (ttEntry != nullptr && ttEntry->visits > edge.node.simulationCount) {
            maxE = std::max(maxE, ttEntry->maxEval);
            avgE = 0.5 * avgE + 0.5 * (ttEntry->evalSum / ttEntry->visits);
            // Transposition symmetry breaking: once an equivalent post-card state has been deeply
            // explored via another card ordering, drop exploration bonus on duplicate permutations!
            effVisits = ttEntry->visits;
        }
        // SP-MCTS Max-Backup blend: deterministic single-agent SL search locks onto the best winning line!
        const double blended = 0.60 * maxE + 0.40 * avgE;
        const double evalRange = std::max(1e-6, bestActionValue - minActionValue);
        qualityValue = (blended - minActionValue) / evalRange;
    }
    if (edge.node.virtualLoss > 0) {
        // AlphaZero Virtual Loss: temporarily penalize in-flight branches so parallel GPU batch descents fan out!
        const double v = static_cast<double>(effVisits);
        const double vl = static_cast<double>(edge.node.virtualLoss);
        qualityValue *= (v / (v + vl));
        effVisits += edge.node.virtualLoss;
    }

    double explorationValue = 0.0;
    if (edge.prior > 0.0f) {
        // AlphaZero Neural PUCT blended with uniform exploration floor (keeps rare miracle combos discoverable!)
        const double invN = 1.0 / std::max<std::size_t>(1, parent.edges.size());
        const double pPrior = 0.75 * static_cast<double>(edge.prior) + 0.25 * invN;
        explorationValue = 1.85 * pPrior * std::sqrt(static_cast<double>(parent.simulationCount + 1)) / (1.0 + static_cast<double>(effVisits));
    } else {
        explorationValue = explorationParameter *
                std::sqrt(std::log(parent.simulationCount + 1.0) / (effVisits + 1.0));
        if (edge.node.simulationCount == 0) {
            // Explore unvisited actions in Expert::getPlayOrdering priority order first!
            explorationValue *= (1.0 - 0.015 * std::min(edgeIdx, 12));
        }
    }

    return qualityValue + explorationValue;
}

int search::BattleScumSearcher2::selectBestEdgeToSearch(const search::BattleScumSearcher2::Node &cur) {
    if (cur.edges.size() == 1) {
        return 0;
    }

    auto bestEdge = 0;
    auto bestEdgeValue = evaluateEdge(cur, bestEdge);

    for (int i = 1; i < cur.edges.size(); ++i) {
        const auto value = evaluateEdge(cur, i);
        if (value > bestEdgeValue) {
            bestEdge = i;
            bestEdgeValue = value;
        }
    }
    return bestEdge;
}

int search::BattleScumSearcher2::selectFirstActionForLeafNode(const search::BattleScumSearcher2::Node &leafNode) {
    // If Neural PUCT priors are populated, expand the highest-prior action first; otherwise Expert::getPlayOrdering index 0!
    if (leafNode.edges.size() > 1 && leafNode.edges[0].prior > 0.0f) {
        int bestIdx = 0;
        float bestPrior = leafNode.edges[0].prior;
        for (int i = 1; i < static_cast<int>(leafNode.edges.size()); ++i) {
            if (leafNode.edges[i].prior > bestPrior) {
                bestPrior = leafNode.edges[i].prior;
                bestIdx = i;
            }
        }
        return bestIdx;
    }
    return 0;
}

static bool isDefenseOrMitigationCard(sts::CardId id) {
    switch (id) {
        case sts::CardId::DEFEND_RED:
        case sts::CardId::SHRUG_IT_OFF:
        case sts::CardId::IMPERVIOUS:
        case sts::CardId::FLAME_BARRIER:
        case sts::CardId::POWER_THROUGH:
        case sts::CardId::GHOSTLY_ARMOR:
        case sts::CardId::TRUE_GRIT:
        case sts::CardId::SECOND_WIND:
        case sts::CardId::IRON_WAVE:
        case sts::CardId::RAGE:
        case sts::CardId::ENTRENCH:
        case sts::CardId::DISARM:
        case sts::CardId::SHOCKWAVE:
        case sts::CardId::INTIMIDATE:
        case sts::CardId::PANIC_BUTTON:
        case sts::CardId::DARK_SHACKLES:
        case sts::CardId::APPARITION:
        case sts::CardId::GOOD_INSTINCTS:
        case sts::CardId::SENTINEL:
        case sts::CardId::BLIND:
        case sts::CardId::FEEL_NO_PAIN:
            return true;
        default:
            return false;
    }
}

static bool isPureBlockCard(sts::CardId id) {
    switch (id) {
        case sts::CardId::DEFEND_RED:
        case sts::CardId::GHOSTLY_ARMOR:
        case sts::CardId::IMPERVIOUS:
        case sts::CardId::PANIC_BUTTON:
        case sts::CardId::ENTRENCH:
        case sts::CardId::GOOD_INSTINCTS:
            return true;
        default:
            return false;
    }
}

static int estimateIncomingDamage(const sts::BattleContext &bc) {
    int total = 0;
    const bool intangible = bc.player.hasStatus<PlayerStatus::INTANGIBLE>();
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.isAlive() || !m.isAttacking()) {
            continue;
        }
        const auto info = m.getMoveBaseDamage(bc);
        if (info.damage <= 0) {
            continue;
        }
        const int perHit = intangible ? 1 : m.calculateDamageToPlayer(bc, info.damage);
        total += std::max(0, perHit) * std::max(1, info.attackCount);
    }
    return total;
}

static bool isUtilityAttackCard(sts::CardId id) {
    switch (id) {
        case sts::CardId::IRON_WAVE:
        case sts::CardId::POMMEL_STRIKE:
        case sts::CardId::UPPERCUT:
        case sts::CardId::CLOTHESLINE:
        case sts::CardId::BASH:
        case sts::CardId::THUNDERCLAP:
        case sts::CardId::REAPER:
        case sts::CardId::FEED:
        case sts::CardId::DROPKICK:
        case sts::CardId::FLASH_OF_STEEL:
        case sts::CardId::HEADBUTT:
            return true;
        default:
            return false;
    }
}

static int estAttackDamagePlayout(const sts::BattleContext &bc, const sts::CardInstance &c, int targetIdx) {
    int base = 6;
    switch (c.getId()) {
        case sts::CardId::BLUDGEON: base = c.isUpgraded() ? 42 : 32; break;
        case sts::CardId::CARNAGE: base = c.isUpgraded() ? 28 : 20; break;
        case sts::CardId::IMMOLATE: base = c.isUpgraded() ? 28 : 21; break;
        case sts::CardId::HEMOKINESIS: base = c.isUpgraded() ? 20 : 15; break;
        case sts::CardId::SEVER_SOUL: base = c.isUpgraded() ? 22 : 16; break;
        case sts::CardId::BLOOD_FOR_BLOOD: base = c.isUpgraded() ? 22 : 18; break;
        case sts::CardId::HAND_OF_GREED: base = c.isUpgraded() ? 25 : 20; break;
        case sts::CardId::HEAVY_BLADE: base = 14 + (c.isUpgraded() ? 4 : 2) * bc.player.strength; break;
        case sts::CardId::UPPERCUT: base = 13; break;
        case sts::CardId::CLOTHESLINE: base = c.isUpgraded() ? 14 : 12; break;
        case sts::CardId::WILD_STRIKE: base = c.isUpgraded() ? 17 : 12; break;
        case sts::CardId::FEED: base = c.isUpgraded() ? 12 : 10; break;
        case sts::CardId::HEADBUTT: base = c.isUpgraded() ? 12 : 9; break;
        case sts::CardId::POMMEL_STRIKE: base = c.isUpgraded() ? 10 : 9; break;
        case sts::CardId::BASH: base = c.isUpgraded() ? 10 : 8; break;
        case sts::CardId::CLEAVE: base = c.isUpgraded() ? 11 : 8; break;
        case sts::CardId::BODY_SLAM: base = bc.player.block; break;
        case sts::CardId::TWIN_STRIKE: base = (c.isUpgraded() ? 7 : 5) * 2 + bc.player.strength; break;
        case sts::CardId::PUMMEL: base = (c.isUpgraded() ? 5 : 4) * (2 + bc.player.strength); break;
        case sts::CardId::SWORD_BOOMERANG: base = (c.isUpgraded() ? 4 : 3) * (3 + bc.player.strength); break;
        case sts::CardId::FIEND_FIRE: base = std::max(1, bc.cards.cardsInHand - 1) * ((c.isUpgraded() ? 10 : 7) + bc.player.strength); break;
        case sts::CardId::WHIRLWIND: base = std::max(0, bc.player.energy) * ((c.isUpgraded() ? 8 : 5) + bc.player.strength); break;
        case sts::CardId::REAPER: base = (c.isUpgraded() ? 5 : 4); break;
        case sts::CardId::RITUAL_DAGGER: base = std::max(15, static_cast<int>(c.specialData)); break;
        default: base = c.isUpgraded() ? 9 : 6; break;
    }
    int dmg = base;
    if (c.getId() != sts::CardId::HEAVY_BLADE && c.getId() != sts::CardId::TWIN_STRIKE &&
        c.getId() != sts::CardId::PUMMEL && c.getId() != sts::CardId::SWORD_BOOMERANG &&
        c.getId() != sts::CardId::FIEND_FIRE && c.getId() != sts::CardId::WHIRLWIND) {
        dmg += bc.player.strength;
    }
    if (bc.player.hasStatus<PlayerStatus::WEAK>()) dmg = (dmg * 3) / 4;
    if (bc.player.hasRelic<RelicId::PEN_NIB>() && (bc.player.penNibCounter == 9 || bc.player.penNibCounter == -1)) dmg *= 2;
    if (targetIdx >= 0 && targetIdx < bc.monsters.monsterCount && bc.monsters.arr[targetIdx].vulnerable > 0) {
        dmg = bc.player.hasRelic<RelicId::PAPER_PHROG>() ? (dmg * 7) / 4 : (dmg * 3) / 2;
    }
    return std::max(0, dmg);
}

static bool isLowImpactPowerVsAwakened(sts::CardId id) {
    switch (id) {
        case sts::CardId::METALLICIZE:
        case sts::CardId::COMBUST:
        case sts::CardId::FIRE_BREATHING:
        case sts::CardId::BRUTALITY:
        case sts::CardId::RUPTURE:
        case sts::CardId::JUGGERNAUT:
        case sts::CardId::EVOLVE:
        case sts::CardId::BERSERK:
            return true;
        default:
            return false;
    }
}

static bool isSetupScalingPotion(sts::Potion p) {
    switch (p) {
        case sts::Potion::CULTIST_POTION:
        case sts::Potion::HEART_OF_IRON:
        case sts::Potion::LIQUID_BRONZE:
        case sts::Potion::STRENGTH_POTION:
        case sts::Potion::DEXTERITY_POTION:
        case sts::Potion::ANCIENT_POTION:
        case sts::Potion::ESSENCE_OF_STEEL:
        case sts::Potion::BLESSING_OF_THE_FORGE:
        case sts::Potion::REGEN_POTION:
        case sts::Potion::POWER_POTION:
        case sts::Potion::FRUIT_JUICE:
        case sts::Potion::ENTROPIC_BREW:
            return true;
        default:
            return false;
    }
}

static bool isDefensiveEmergencyPotion(sts::Potion p) {
    switch (p) {
        case sts::Potion::GHOST_IN_A_JAR:
        case sts::Potion::BLOCK_POTION:
        case sts::Potion::SPEED_POTION:
        case sts::Potion::GAMBLERS_BREW:
        case sts::Potion::SWIFT_POTION:
        case sts::Potion::ENERGY_POTION:
        case sts::Potion::LIQUID_MEMORIES:
            return true;
        default:
            return false;
    }
}

void search::BattleScumSearcher2::playoutRandom(BattleContext &state, std::vector<Action> &actionStack) {
    Node tempNode; // temp
    const bool isHeart = state.encounter == MonsterEncounter::THE_HEART;
    const bool isMajorFight = isHeart || isBossEncounter(state.encounter) || state.encounter == MonsterEncounter::SHIELD_AND_SPEAR;
    while (!isTerminalState(state)) {
        ++simulationIdx;
        enumerateActionsForNode(tempNode, state);
        if (tempNode.edges.empty()) {
            std::cerr << state.seed << " " << simulationIdx << std::endl;
            std::cerr << state.monsters.arr[0].getName() << " " << state.floorNum << " " << monsterEncounterStrings[static_cast<int>(state.encounter)] << std::endl;
            assert(false);
        }

        const int totalEdges = static_cast<int>(tempNode.edges.size());
        int selectedIdx = 0;
        if (totalEdges > 1 && state.inputState == InputState::PLAYER_NORMAL) {
            int cardCount = 0;
            while (cardCount < totalEdges && tempNode.edges[cardCount].action.getActionType() == ActionType::CARD) {
                ++cardCount;
            }
            int potionEnd = cardCount;
            while (potionEnd < totalEdges && tempNode.edges[potionEnd].action.getActionType() == ActionType::POTION) {
                ++potionEnd;
            }
            const int potionCount = potionEnd - cardCount;
            const int incoming = estimateIncomingDamage(state);
            const int deficit = incoming - state.player.block;
            const bool lethalIncoming = deficit >= state.player.curHp;
            const bool heavyIncoming = deficit > 0 && deficit * 2 >= state.player.curHp;
            const bool lowHp = state.player.curHp * 2 < state.player.maxHp || state.player.curHp <= 25;
            const int roll = std::uniform_int_distribution<int>(0, 99)(randGen);
            // Smart potion timing: drink setup/scaling potions early (Turn 1-2 of Heart/Boss),
            // NEVER waste Ghost in a Jar / Block Potion on 0-damage turns (e.g. Heart Turn 1!),
            // and drink emergency/defensive potions urgently under lethal or Heart Turn 2-3 nukes!
            int smartPotIdxs[12];
            int smartPotCount = 0;
            if (potionCount > 0) {
                for (int pi = cardCount; pi < potionEnd && smartPotCount < 12; ++pi) {
                    const int slot = tempNode.edges[pi].action.getSourceIdx();
                    if (slot < 0 || slot >= state.potionCapacity) continue;
                    const auto pot = state.potions[slot];
                    if (pot == sts::Potion::SMOKE_BOMB && isMajorFight) continue;
                    if (isDefensiveEmergencyPotion(pot) && deficit <= 0 && !isHeart) continue;
                    if ((pot == sts::Potion::GHOST_IN_A_JAR || pot == sts::Potion::BLOCK_POTION || pot == sts::Potion::SPEED_POTION) && deficit <= 0) continue;
                    if (isHeart && state.turn == 1 && !isSetupScalingPotion(pot)) continue;
                    smartPotIdxs[smartPotCount++] = pi;
                }
            }
            const int potionChance = smartPotCount > 0
                ? (lethalIncoming ? 75 : (isHeart ? (state.turn <= 3 ? 34 : 20) : (isMajorFight ? 10 : (lowHp ? 4 : 1))))
                : 0;
            if (potionChance > 0 && roll < potionChance) {
                selectedIdx = smartPotIdxs[std::uniform_int_distribution<int>(0, smartPotCount - 1)(randGen)];
            } else if (cardCount > 0 && roll < 97) {
                const bool keepBlock = state.player.hasStatus<PlayerStatus::BARRICADE>() || state.player.hasRelic<RelicId::CALIPERS>();
                const bool heartCapped = isHeart && state.monsters.monsterCount > 0 && state.monsters.arr[0].uniquePower1 == 0;
                bool hasLongCorruptionSupport =
                    state.player.hasStatus<PlayerStatus::BARRICADE>() ||
                    state.player.hasStatus<PlayerStatus::FEEL_NO_PAIN>() ||
                    state.player.hasStatus<PlayerStatus::DARK_EMBRACE>() ||
                    state.player.hasRelic<RelicId::DEAD_BRANCH>();
                if (!hasLongCorruptionSupport && isMajorFight && state.turn <= 2) {
                    auto isSupp = [](CardId id) {
                        return id == CardId::BARRICADE || id == CardId::FEEL_NO_PAIN || id == CardId::DARK_EMBRACE;
                    };
                    for (int hi = 0; hi < state.cards.cardsInHand && !hasLongCorruptionSupport; ++hi) {
                        if (isSupp(state.cards.hand[hi].getId())) hasLongCorruptionSupport = true;
                    }
                    for (const auto &dc : state.cards.drawPile) {
                        if (isSupp(dc.getId())) { hasLongCorruptionSupport = true; break; }
                    }
                }

                // Scan encounter-specific monster mechanics once per ply (O(monsterCount), ~5ns).
                bool anyAttacking = false;
                bool anyMultiHitAttack = false;
                bool hasEnrage = false;
                bool hasAsleep = false;
                bool hasCuriosity = false;
                int timeWarpClock = -1;
                for (int mi = 0; mi < state.monsters.monsterCount; ++mi) {
                    const auto &m = state.monsters.arr[mi];
                    if (!m.isAlive()) continue;
                    if (m.isAttacking()) {
                        anyAttacking = true;
                        const auto dmgInfo = m.getMoveBaseDamage(state);
                        if (dmgInfo.attackCount >= 2) anyMultiHitAttack = true;
                    }
                    if (m.hasStatus<MS::ENRAGE>()) hasEnrage = true;
                    if (m.hasStatus<MS::ASLEEP>()) hasAsleep = true;
                    if (m.hasStatus<MS::CURIOSITY>()) hasCuriosity = true;
                    if (m.hasStatus<MS::TIME_WARP>()) timeWarpClock = m.getStatus<MS::TIME_WARP>();
                }

                // Scan hand flags for Ironclad combo ordering (O(cardCount), ~10ns).
                bool hasOtherDraw = false;
                bool hasHighPrioKeep = false;
                bool hasPlayablePower = false;
                bool hasPlayableAttack = false;
                bool hasPlayableBlock = false;
                bool hasPlayableVuln = false;
                for (int i = 0; i < cardCount; ++i) {
                    const auto &c = state.cards.hand[tempNode.edges[i].action.getSourceIdx()];
                    const auto cid = c.getId();
                    if (c.getType() == CardType::POWER && (!hasCuriosity || !isLowImpactPowerVsAwakened(cid))) {
                        hasPlayablePower = true;
                    }
                    if (c.getType() == CardType::ATTACK) hasPlayableAttack = true;
                    if (isDefenseOrMitigationCard(cid) && cid != CardId::DEFEND_RED) hasPlayableBlock = true;
                    if (cid == CardId::OFFERING || cid == CardId::BURNING_PACT || cid == CardId::POMMEL_STRIKE ||
                        cid == CardId::SHRUG_IT_OFF || cid == CardId::MASTER_OF_STRATEGY) {
                        hasOtherDraw = true;
                    }
                    if (cid == CardId::BASH || cid == CardId::SHOCKWAVE || cid == CardId::UPPERCUT ||
                        cid == CardId::THUNDERCLAP || cid == CardId::TRIP) {
                        hasPlayableVuln = true;
                    }
                    if (cid == CardId::CORRUPTION || cid == CardId::DARK_EMBRACE || cid == CardId::FEEL_NO_PAIN ||
                        cid == CardId::BARRICADE || cid == CardId::DEMON_FORM || cid == CardId::OFFERING ||
                        cid == CardId::IMPERVIOUS || cid == CardId::SHOCKWAVE || cid == CardId::DISARM ||
                        cid == CardId::SPOT_WEAKNESS || cid == CardId::LIMIT_BREAK || cid == CardId::ENTRENCH ||
                        cid == CardId::BATTLE_TRANCE || cid == CardId::APPARITION) {
                        hasHighPrioKeep = true;
                    }
                }

                int best1Idx = -1, best2Idx = -1;
                int best1Score = -99999, best2Score = -99999;

                for (int i = 0; i < cardCount; ++i) {
                    const auto &act = tempNode.edges[i].action;
                    const auto &c = state.cards.hand[act.getSourceIdx()];
                    const auto cid = c.getId();
                    const auto ctype = c.getType();
                    int score = 100 - Expert::getPlayOrdering(cid);

                    // 1. Zero-value / conditional card guards
                    if (cid == CardId::ENTRENCH) {
                        if (state.player.block < 6) score -= 95;
                        else if (state.player.block >= 15) score += 45;
                    } else if (cid == CardId::LIMIT_BREAK) {
                        if (state.player.strength <= 0) score -= 110;
                        else if (state.player.strength >= 4) score += 45;
                    } else if (cid == CardId::SPOT_WEAKNESS) {
                        if (!anyAttacking) score -= 110;
                        else score += 35;
                    } else if (cid == CardId::BODY_SLAM) {
                        if (state.player.block < 8 && (hasPlayableBlock || state.player.energy >= 2)) score -= 65;
                        else if (state.player.block >= 20) score += 45;
                    } else if (cid == CardId::BATTLE_TRANCE && hasOtherDraw) {
                        score -= 55;
                    } else if ((cid == CardId::FIEND_FIRE || cid == CardId::SECOND_WIND || cid == CardId::SEVER_SOUL) && hasHighPrioKeep) {
                        score -= 75;
                    } else if ((cid == CardId::FLEX || cid == CardId::DOUBLE_TAP) && !hasPlayableAttack) {
                        score -= 80;
                    } else if (cid == CardId::CORRUPTION && isMajorFight && state.turn <= 2 && !hasLongCorruptionSupport) {
                        score -= 45;
                    }

                    // 2. Boss/Elite-specific tactical IQ
                    if (hasEnrage && ctype == CardType::SKILL && !lethalIncoming) {
                        if (cid != CardId::OFFERING && !(deficit >= 18 && (cid == CardId::IMPERVIOUS || cid == CardId::FLAME_BARRIER || cid == CardId::DISARM || cid == CardId::SHOCKWAVE))) {
                            score -= 90;
                        }
                    }
                    if (hasAsleep) {
                        if (ctype == CardType::POWER) score += 75;
                        else if (ctype == CardType::ATTACK && hasPlayablePower) score -= 70;
                    }
                    if (hasCuriosity && ctype == CardType::POWER && isLowImpactPowerVsAwakened(cid)) {
                        score -= 95;
                    }
                    if (timeWarpClock == 11) {
                        if (cid == CardId::STRIKE_RED || cid == CardId::DEFEND_RED || cid == CardId::ANGER ||
                            cid == CardId::CLEAVE || cid == CardId::IRON_WAVE) {
                            score -= 55;
                        }
                    }
                    if (heartCapped && ctype == CardType::ATTACK && !isUtilityAttackCard(cid)) {
                        score -= 130;
                    }

                    // 3. Defense vs Offense context + Artifact stripping before Disarm/Dark Shackles
                    if (deficit > 0) {
                        if (isDefenseOrMitigationCard(cid)) {
                            score += heavyIncoming ? 75 : 52;
                        }
                        if ((cid == CardId::DISARM || cid == CardId::DARK_SHACKLES) && anyMultiHitAttack) {
                            const int dtIdx = act.getTargetIdx();
                            const bool hasArt = (dtIdx >= 0 && dtIdx < state.monsters.monsterCount && state.monsters.arr[dtIdx].artifact > 0);
                            if (hasArt && hasPlayableVuln) {
                                score -= 45; // Strip Artifact with Bash/Uppercut/Shockwave before wasting Disarm!
                            } else if (!hasArt) {
                                score += isHeart ? 85 : 65;
                            }
                        }
                    } else if (!keepBlock && isPureBlockCard(cid)) {
                        score -= 125;
                    }
                    if (isHeart && cid == CardId::DISARM && state.monsters.monsterCount > 0 && state.monsters.arr[0].artifact == 0) {
                        score += 55; // Disarm on Heart saves 30-45 damage EVERY cycle!
                    }

                    // 4. 1-Turn Lethal detection, Multi-Monster Focus Fire, Champ 50% Phase Guard & Vulnerable ordering
                    if (ctype == CardType::ATTACK && !heartCapped) {
                        const int tIdx = c.requiresTarget() ? act.getTargetIdx() : 0;
                        if (tIdx >= 0 && tIdx < state.monsters.monsterCount && state.monsters.arr[tIdx].isAlive()) {
                            const auto &m = state.monsters.arr[tIdx];
                            const int estDmg = estAttackDamagePlayout(state, c, tIdx);
                            if (estDmg >= m.curHp + m.block) {
                                int killBonus = (state.monsters.monstersAlive == 1) ? 120 : (m.isAttacking() ? 95 : 65);
                                if (cid == CardId::FEED || cid == CardId::REAPER || cid == CardId::HAND_OF_GREED || cid == CardId::RITUAL_DAGGER) {
                                    killBonus += 45;
                                }
                                score += killBonus;
                            } else {
                                if (m.vulnerable == 0 && hasPlayableVuln) {
                                    if (cid == CardId::BASH || cid == CardId::UPPERCUT || cid == CardId::THUNDERCLAP) {
                                        score += 32;
                                    }
                                }
                                // Grandmaster A20 Priority Target Selection in Multi-Monster Fights
                                if (state.monsters.monstersAlive > 1 && c.requiresTarget()) {
                                    switch (m.id) {
                                        case MonsterId::DONU: score += 48; break;           // Kill Donu first before +3 Str snowballs!
                                        case MonsterId::RED_SLAVER: score += 55; break;     // Kill Red Slaver before Entangled!
                                        case MonsterId::BLUE_SLAVER: score += 28; break;    // Kill Blue Slaver before Taskmaster!
                                        case MonsterId::MYSTIC: score += 52; break;         // Kill Healer before +20 HP/turn loop!
                                        case MonsterId::DAGGER: score += 65; break;         // Kill Reptomancer Daggers before 25-dmg Explode!
                                        case MonsterId::SPIRE_SPEAR: score += 14; break;    // Slight edge to Spear without forcing bad Heart HP entry!
                                        case MonsterId::SENTRY:
                                            if (state.encounter == MonsterEncounter::SENTRY_AND_SPHERE) score += 45;
                                            break;
                                        case MonsterId::TORCH_HEAD:
                                            if (m.isAttacking()) score += 32;
                                            break;
                                        default: break;
                                    }
                                }
                                // Grandmaster A20 The Champ 50% Phase-2 Guard: avoid triggering Execute before scaling!
                                if (m.id == MonsterId::THE_CHAMP && m.curHp > m.maxHp / 2) {
                                    const int postHp = m.curHp - std::max(0, estDmg - m.block);
                                    const bool hasChampScaling =
                                        state.player.strength >= 8 ||
                                        state.player.hasStatus<PlayerStatus::BARRICADE>() ||
                                        state.player.hasStatus<PlayerStatus::DEMON_FORM>();
                                    if (postHp <= m.maxHp / 2 && postHp > 75 && !hasChampScaling && state.turn < 7) {
                                        score -= 52;
                                    }
                                }
                            }
                        }
                    } else if ((cid == CardId::SHOCKWAVE || cid == CardId::TRIP) && hasPlayableAttack) {
                        score += 32;
                    }
                    // Vs The Champ Phase 1 (>50% HP): strongly prioritize scaling Powers/Strength before splitting!
                    if (state.encounter == MonsterEncounter::CHAMP &&
                        state.monsters.monsterCount > 0 &&
                        state.monsters.arr[0].curHp > state.monsters.arr[0].maxHp / 2 &&
                        (ctype == CardType::POWER || cid == CardId::SPOT_WEAKNESS || cid == CardId::LIMIT_BREAK)) {
                        score += 32;
                    }

                    // Small jitter (+0..9) to keep MCTS playouts diverse across close cards
                    score += std::uniform_int_distribution<int>(0, 9)(randGen);

                    if (score > best1Score) {
                        best2Score = best1Score;
                        best2Idx = best1Idx;
                        best1Score = score;
                        best1Idx = i;
                    } else if (score > best2Score) {
                        best2Score = score;
                        best2Idx = i;
                    }
                }

                if (best1Idx < 0 || best1Score < 0) {
                    // Only negative-value/harmful plays left (e.g. pure block at 0 damage, attacks into Heart Invincible 0, etc.)
                    selectedIdx = totalEdges - 1; // END_TURN
                } else if (best2Idx >= 0 && best2Score >= 0 && roll >= 74 && roll < 93) {
                    selectedIdx = best2Idx;
                } else if (roll >= 93) {
                    selectedIdx = std::uniform_int_distribution<int>(0, cardCount - 1)(randGen);
                } else {
                    selectedIdx = best1Idx;
                }
            } else {
                selectedIdx = totalEdges - 1; // END_TURN
            }
        } else if (totalEdges > 1) {
            // CARD_SELECT edges are sorted best-first: triangular distribution favors top choices while exploring alternatives.
            auto sdist = std::uniform_int_distribution<int>(0, totalEdges - 1);
            selectedIdx = std::min(sdist(randGen), sdist(randGen));
        }

        const auto action = tempNode.edges[selectedIdx].action;
        actionStack.push_back(action);
        action.execute(state);

        tempNode.edges.clear();
    }
}

void search::BattleScumSearcher2::enumerateActionsForNode(search::BattleScumSearcher2::Node &node,
                                                               const BattleContext &bc,
                                                               bool computePriors) {
    switch (bc.inputState) {
        case InputState::PLAYER_NORMAL:
            enumerateCardActions(node, bc);
            enumeratePotionActions(node, bc);
            node.edges.push_back({Action(ActionType::END_TURN)});
            if (computePriors && CombatNN::globalInstance().hasCombatNet && node.edges.size() > 1) {
                std::vector<Action> acts;
                acts.reserve(node.edges.size());
                for (const auto &e : node.edges) {
                    acts.push_back(e.action);
                }
                std::vector<float> priors;
                node.nnValue = CombatNN::globalInstance().evalCombatPolicyAndValue(bc, acts, priors);
                for (std::size_t i = 0; i < node.edges.size(); ++i) {
                    node.edges[i].prior = priors[i];
                }
            }
            break;

        case InputState::CARD_SELECT:
            enumerateCardSelectActions(node, bc);
            break;

        default:
#ifdef sts_asserts
            std::cerr << "enumerateActionsForNode: invalid input state: " << static_cast<int>(bc.inputState) << std::endl;
            assert(false);
#endif
            break;
    }

#ifdef sts_print_debug
    std::cout << "{ (" << node.edges.size() << ") ";
    for (int i = 0; i < node.edges.size(); ++i) {
        node.edges[i].action.printDesc(std::cout, bc) << ", ";
    }
    std::cout << " }" << std::endl;
#endif
}

void search::BattleScumSearcher2::enumerateCardActions(search::BattleScumSearcher2::Node &node,
                                                            const BattleContext &bc) {
    if (!bc.isCardPlayAllowed()) {
        return;
    }

    fixed_list<std::pair<int,int>, 10> playableHandIdxs;
    for (int handIdx = 0; handIdx < bc.cards.cardsInHand; ++handIdx) {
        const auto &c = bc.cards.hand[handIdx];
        if (!c.canUseOnAnyTarget(bc)) {
            continue;
        }

        bool isUniqueAction = true;

        // Deduplicate against ALL earlier playable cards in hand (not only handIdx-1!), eliminating duplicate Strike/Defend branches.
        for (const auto &prevPair : playableHandIdxs) {
            const auto &prevCard = bc.cards.hand[prevPair.first];
            if (c.id == prevCard.id &&
                c.getUpgradeCount() == prevCard.getUpgradeCount() &&
                c.costForTurn == prevCard.costForTurn &&
                c.cost == prevCard.cost &&
                c.freeToPlayOnce == prevCard.freeToPlayOnce &&
                c.specialData == prevCard.specialData) {
                isUniqueAction = false;
                break;
            }
        }

        if (isUniqueAction) {
            playableHandIdxs.push_back( {handIdx, search::Expert::getPlayOrdering(c.getId())} );
        }
    }

    std::sort(playableHandIdxs.begin(), playableHandIdxs.end(), [](auto a, auto b) { return a.second < b.second; });

    // Order targetable monsters by priority (focus-fire outer Sentries first, else lowest effective HP attacking targets!).
    const bool isSentries = bc.encounter == MonsterEncounter::THREE_SENTRIES;
    fixed_list<std::pair<int, int>, 5> targetOrder;
    for (int tIdx = 0; tIdx < bc.monsters.monsterCount; ++tIdx) {
        const auto &m = bc.monsters.arr[tIdx];
        if (!m.isTargetable()) {
            continue;
        }
        int ehp = m.curHp + m.block;
        int prio = ehp - (m.isAttacking() ? 25 : 0);
        if (isSentries && (tIdx == 0 || tIdx == 2)) {
            prio -= 35; // Killing an outer Sentry first halves peak incoming Sentry damage!
        }
        targetOrder.push_back({tIdx, prio});
    }
    std::sort(targetOrder.begin(), targetOrder.end(), [](auto a, auto b) { return a.second < b.second; });

    for (auto pair : playableHandIdxs) {
        const auto handIdx = pair.first;
        const auto &c = bc.cards.hand[handIdx];

        if (c.requiresTarget()) {
            for (const auto &tp : targetOrder) {
                node.edges.push_back({Action(ActionType::CARD, handIdx, tp.first)});
            }
        } else {
            node.edges.push_back({Action(ActionType::CARD, handIdx)});
        }
    }

}

void search::BattleScumSearcher2::enumeratePotionActions(search::BattleScumSearcher2::Node &node,
                                                              const BattleContext &bc) {

    const auto hasValidTarget = bc.monsters.getTargetableCount() > 0;

    int foundPotions = 0;
    for (int pIdx = 0; pIdx < bc.potionCapacity; ++pIdx) {

        const auto p = bc.potions[pIdx];
        if (p == Potion::EMPTY_POTION_SLOT) {
            continue;
        }
        ++foundPotions;

        // Fairy in a Bottle triggers automatically on lethal damage; never enumerate discarding it.
        if (p == Potion::FAIRY_POTION) {
            continue;
        }

        if (!potionRequiresTarget(p)) {
            node.edges.push_back({Action(ActionType::POTION, pIdx)});
            continue;
        }

        // potion requires target
        if (!hasValidTarget) {
            node.edges.push_back({Action(ActionType::POTION, pIdx, -1)});
            continue;
        }

        // there is a valid target
        for (int tIdx = 0; tIdx < bc.monsters.monsterCount; ++tIdx) {
            if (bc.monsters.arr[tIdx].isTargetable()) {
                node.edges.push_back({Action(ActionType::POTION, pIdx, tIdx)});
            }
        }
    }
}

template <typename ForwardIt>
void setupCardOptionsHelper(
        search::BattleScumSearcher2::Node &node,
        const ForwardIt begin,
        const ForwardIt end,
        bool preferWorst = false,
        const std::function<bool(const CardInstance &)> &p = nullptr) {
    struct Opt { int idx; int score; };
    std::vector<Opt> opts;
    opts.reserve(16);
    for (int i = 0; begin + i != end; ++i) {
        const auto &c = begin[i];
        if (p && !p(c)) {
            continue;
        }
        // Deduplicate identical cards in hand/discard/exhaust/draw so MCTS doesn't waste branches on 4 identical Strikes!
        bool dup = false;
        for (const auto &prev : opts) {
            const auto &pc = begin[prev.idx];
            if (c.id == pc.id &&
                c.getUpgradeCount() == pc.getUpgradeCount() &&
                c.costForTurn == pc.costForTurn &&
                c.freeToPlayOnce == pc.freeToPlayOnce &&
                c.specialData == pc.specialData) {
                dup = true;
                break;
            }
        }
        if (dup) {
            continue;
        }
        int score = search::Expert::getPlayOrdering(c.getId());
        if (preferWorst) {
            // Sort curses/statuses first (most negative), then Sentinel/Strikes/Defends, then worst cards!
            if (c.getType() == CardType::CURSE || c.getType() == CardType::STATUS) {
                score = -1000 - score;
            } else if (c.getId() == CardId::SENTINEL) {
                score = -700;
            } else if (c.getId() == CardId::STRIKE_RED) {
                score = -350;
            } else if (c.getId() == CardId::DEFEND_RED) {
                score = -250;
            } else {
                score = -score;
            }
        }
        opts.push_back({i, score});
    }
    std::sort(opts.begin(), opts.end(), [](const Opt &a, const Opt &b) { return a.score < b.score; });
    for (const auto &o : opts) {
        node.edges.push_back({search::Action(search::ActionType::SINGLE_CARD_SELECT, o.idx)});
    }
}

static void pushUniqueMask(search::BattleScumSearcher2::Node &node, int mask, fixed_list<int, 10> &seen) {
    for (int m : seen) {
        if (m == mask) {
            return;
        }
    }
    seen.push_back(mask);
    node.edges.push_back({search::Action(search::ActionType::MULTI_CARD_SELECT, mask)});
}

void search::BattleScumSearcher2::enumerateCardSelectActions(search::BattleScumSearcher2::Node &node,
                                                                  const BattleContext &bc) {

    switch (bc.cardSelectInfo.cardSelectTask) {
        case CardSelectTask::ARMAMENTS:
            setupCardOptionsHelper(node, bc.cards.hand.begin(), bc.cards.hand.begin() + bc.cards.cardsInHand,
                                   false, [](const CardInstance &c) { return c.canUpgrade(); });
            break;

        case CardSelectTask::CODEX: {
            std::array<std::pair<int, int>, 3> order;
            for (int i = 0; i < 3; ++i) {
                order[i] = {i, search::Expert::getPlayOrdering(bc.cardSelectInfo.cards[i])};
            }
            std::sort(order.begin(), order.end(), [](auto a, auto b) { return a.second < b.second; });
            for (const auto &p : order) {
                node.edges.push_back({Action(search::ActionType::SINGLE_CARD_SELECT, p.first)});
            }
            node.edges.push_back({Action(search::ActionType::SINGLE_CARD_SELECT, 3)}); // skip last
            break;
        }

        case CardSelectTask::DISCOVERY: {
            std::array<std::pair<int, int>, 3> order;
            for (int i = 0; i < 3; ++i) {
                order[i] = {i, search::Expert::getPlayOrdering(bc.cardSelectInfo.cards[i])};
            }
            std::sort(order.begin(), order.end(), [](auto a, auto b) { return a.second < b.second; });
            for (const auto &p : order) {
                node.edges.push_back({Action(search::ActionType::SINGLE_CARD_SELECT, p.first)});
            }
            break;
        }

        case CardSelectTask::DUAL_WIELD:
            setupCardOptionsHelper(node, bc.cards.hand.begin(), bc.cards.hand.begin() + bc.cards.cardsInHand,
                                   false, [](const CardInstance &c) {
                                       return c.getType() == CardType::POWER || c.getType() == CardType::ATTACK;
                                   });
            break;

        case CardSelectTask::EXHUME:
            setupCardOptionsHelper(node, bc.cards.exhaustPile.begin(), bc.cards.exhaustPile.end(),
                                   false, [](const auto &c) { return c.getId() != CardId::EXHUME; });
            break;

        case CardSelectTask::EXHAUST_ONE:
            setupCardOptionsHelper(node, bc.cards.hand.begin(), bc.cards.hand.begin() + bc.cards.cardsInHand, true);
            break;

        case CardSelectTask::FORETHOUGHT:
        case CardSelectTask::WARCRY:
            setupCardOptionsHelper(node, bc.cards.hand.begin(), bc.cards.hand.begin() + bc.cards.cardsInHand, true);
            break;

        case CardSelectTask::HEADBUTT:
        case CardSelectTask::LIQUID_MEMORIES_POTION:
            setupCardOptionsHelper(node, bc.cards.discardPile.begin(), bc.cards.discardPile.end(), false);
            break;

        case CardSelectTask::SECRET_TECHNIQUE:
            setupCardOptionsHelper(node, bc.cards.drawPile.begin(), bc.cards.drawPile.end(),
                                   false, [](const CardInstance &c) {
                                       return c.getType() == CardType::SKILL;
                                   });
            break;

        case CardSelectTask::SECRET_WEAPON:
            setupCardOptionsHelper(node, bc.cards.drawPile.begin(), bc.cards.drawPile.end(),
                                   false, [](const CardInstance &c) {
                                       return c.getType() == CardType::ATTACK;
                                   });
            break;

        case CardSelectTask::EXHAUST_MANY: {
            // Properly support Purity / Elixir up to pickCount cards!
            const int n = bc.cards.cardsInHand;
            const int limit = std::min(n, bc.cardSelectInfo.pickCount > 0 ? bc.cardSelectInfo.pickCount : n);
            fixed_list<std::pair<int, int>, 10> ranked;
            for (int i = 0; i < n; ++i) {
                const auto &c = bc.cards.hand[i];
                int score = search::Expert::getPlayOrdering(c.getId());
                if (c.getType() == CardType::CURSE || c.getType() == CardType::STATUS) {
                    score += 1000;
                } else if (c.getId() == CardId::SENTINEL) {
                    score += 700;
                } else if (c.getId() == CardId::STRIKE_RED) {
                    score += 320;
                } else if (c.getId() == CardId::DEFEND_RED) {
                    score += 240;
                }
                ranked.push_back({i, score});
            }
            std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.second > b.second; });
            fixed_list<int, 10> seen;
            int junkMask = 0, junkCnt = 0;
            int basicMask = 0, basicCnt = 0;
            for (const auto &p : ranked) {
                if (p.second >= 700 && junkCnt < limit) {
                    junkMask |= (1 << p.first);
                    ++junkCnt;
                }
                if (p.second >= 240 && basicCnt < limit) {
                    basicMask |= (1 << p.first);
                    ++basicCnt;
                }
            }
            if (basicMask != 0) pushUniqueMask(node, basicMask, seen);
            if (junkMask != 0) pushUniqueMask(node, junkMask, seen);
            for (int k : {limit, std::min(limit, 3), std::min(limit, 2), 1}) {
                if (k <= 0 || k > n) continue;
                int mask = 0;
                for (int j = 0; j < k; ++j) mask |= (1 << ranked[j].first);
                pushUniqueMask(node, mask, seen);
            }
            pushUniqueMask(node, 0, seen);
            break;
        }

        case CardSelectTask::GAMBLE: {
            // Properly support Gambling Chip & Gambler's Brew (top-3 STS1 relic & potion)!
            const int n = bc.cards.cardsInHand;
            fixed_list<std::pair<int, int>, 10> ranked;
            for (int i = 0; i < n; ++i) {
                const auto &c = bc.cards.hand[i];
                int score = search::Expert::getPlayOrdering(c.getId());
                if (c.getType() == CardType::CURSE || c.getType() == CardType::STATUS) {
                    score += 1000;
                } else if (!c.canUseOnAnyTarget(bc)) {
                    score += 500;
                } else if (c.getId() == CardId::STRIKE_RED) {
                    score += 260;
                } else if (c.getId() == CardId::DEFEND_RED) {
                    score += 210;
                }
                ranked.push_back({i, score});
            }
            std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.second > b.second; });
            fixed_list<int, 10> seen;
            int badMask = 0;
            int junkMask = 0;
            for (const auto &p : ranked) {
                if (p.second >= 200) badMask |= (1 << p.first);
                if (p.second >= 500) junkMask |= (1 << p.first);
            }
            if (badMask != 0) pushUniqueMask(node, badMask, seen);
            if (junkMask != 0) pushUniqueMask(node, junkMask, seen);
            if (n > 0) pushUniqueMask(node, (1 << n) - 1, seen); // full-hand mulligan (lifesaver vs Heart Turn 2!)
            for (int k : {std::max(1, n - 1), std::min(n, 3), std::min(n, 2), 1}) {
                if (k <= 0 || k > n) continue;
                int mask = 0;
                for (int j = 0; j < k; ++j) mask |= (1 << ranked[j].first);
                pushUniqueMask(node, mask, seen);
            }
            pushUniqueMask(node, 0, seen);
            break;
        }

        default:
#ifdef sts_asserts
            assert(false);
#endif
            break;
    }
}

double getNonMinionMonsterCurHpRatio(const BattleContext &bc) {
    int curHpTotal = 0;
    int maxHpTotal = 0;

    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.hasStatus<MS::MINION>() && m.id != sts::MonsterId::INVALID) {
            curHpTotal += m.curHp;
            maxHpTotal += m.maxHp;
        }
    }

    if (curHpTotal == 0 || maxHpTotal == 0) {
        return 0;
    }

    return (double)curHpTotal / maxHpTotal;
}

static double potionPreserveValue(sts::Potion p, bool isHeart, bool isShieldSpear, bool isBoss, bool isElite) {
    if (isHeart || p == sts::Potion::EMPTY_POTION_SLOT || p == sts::Potion::INVALID) {
        return 0.0;
    }
    // Tier S: Heart-winning / revive / huge scaling consumables
    double hallwayVal = 12.0;
    switch (p) {
        case sts::Potion::FAIRY_POTION:
        case sts::Potion::GHOST_IN_A_JAR:
        case sts::Potion::CULTIST_POTION:
        case sts::Potion::DUPLICATION_POTION:
        case sts::Potion::GAMBLERS_BREW:
        case sts::Potion::SWIFT_POTION:
        case sts::Potion::LIQUID_MEMORIES:
        case sts::Potion::AMBROSIA:
        case sts::Potion::FOCUS_POTION:
        case sts::Potion::ENTROPIC_BREW:
        case sts::Potion::HEART_OF_IRON:
        case sts::Potion::FRUIT_JUICE:
            hallwayVal = 20.0;
            break;
        case sts::Potion::ANCIENT_POTION:
        case sts::Potion::BLESSING_OF_THE_FORGE:
        case sts::Potion::DEXTERITY_POTION:
        case sts::Potion::STRENGTH_POTION:
        case sts::Potion::REGEN_POTION:
        case sts::Potion::LIQUID_BRONZE:
        case sts::Potion::POTION_OF_CAPACITY:
        case sts::Potion::ENERGY_POTION:
        case sts::Potion::POWER_POTION:
        case sts::Potion::DISTILLED_CHAOS:
            hallwayVal = 15.0;
            break;
        default:
            hallwayVal = 12.0;
            break;
    }
    if (isShieldSpear) {
        return hallwayVal * 0.40;
    }
    if (isBoss) {
        return hallwayVal * 0.50;
    }
    if (isElite) {
        return hallwayVal * 0.70;
    }
    return hallwayVal;
}

static bool isEliteFight(sts::MonsterEncounter e) {
    switch (e) {
        case sts::MonsterEncounter::GREMLIN_NOB:
        case sts::MonsterEncounter::LAGAVULIN:
        case sts::MonsterEncounter::THREE_SENTRIES:
        case sts::MonsterEncounter::GREMLIN_LEADER:
        case sts::MonsterEncounter::SLAVERS:
        case sts::MonsterEncounter::BOOK_OF_STABBING:
        case sts::MonsterEncounter::GIANT_HEAD:
        case sts::MonsterEncounter::NEMESIS:
        case sts::MonsterEncounter::REPTOMANCER:
        case sts::MonsterEncounter::LAGAVULIN_EVENT:
        case sts::MonsterEncounter::COLOSSEUM_EVENT_NOBS:
            return true;
        default:
            return false;
    }
}

double search::BattleScumSearcher2::evaluateEndState(const BattleContext &bc) {
    const bool isHeart = bc.encounter == MonsterEncounter::THE_HEART;
    const bool isShieldSpear = bc.encounter == MonsterEncounter::SHIELD_AND_SPEAR;
    const bool isBoss = isBossEncounter(bc.encounter);
    const bool isElite = isEliteFight(bc.encounter);

    if (bc.outcome == Outcome::PLAYER_VICTORY) {
        // SL single-fight objective:
        // 1) Account for exact post-combat healing (Burning Blood, Black Blood, Meat on the Bone),
        // 2) While HP loss is low, strictly conserve potions & Lizard Tail for harder fights,
        // 3) Reward permanent meta-scaling (Feed max HP, Hand of Greed gold, Writhing Mass curse avoidance,
        //    recovered stolen gold) AND cross-combat relic setup (Incense Burner, Pen Nib, Nunchaku, Happy Flower, Ink Bottle).
        int postHp = bc.player.curHp;
        if (bc.player.hasRelic<RelicId::BURNING_BLOOD>()) {
            postHp = std::min(bc.player.maxHp, postHp + 6);
        }
        if (bc.player.hasRelic<RelicId::BLACK_BLOOD>()) {
            postHp = std::min(bc.player.maxHp, postHp + 12);
        }
        if (bc.player.hasRelic<RelicId::MEAT_ON_THE_BONE>() && postHp <= bc.player.maxHp / 2) {
            postHp = std::min(bc.player.maxHp, postHp + 12);
        }

        double potionScore = 0.0;
        if (!isHeart) {
            for (int i = 0; i < bc.potionCapacity; ++i) {
                potionScore += potionPreserveValue(bc.potions[i], isHeart, isShieldSpear, isBoss, isElite);
            }
            // If finishing critically low HP, surviving with enough HP outweighs hoarding potions.
            const double hpScale = std::min(1.0, std::max(0.35, static_cast<double>(postHp) / 26.0));
            potionScore *= hpScale;
        }

        double relicSetupBonus = 0.0;
        if (!isHeart) {
            if (bc.player.hasRelic<RelicId::INCENSE_BURNER>()) {
                const int ib = bc.player.incenseBurnerCounter;
                if (isShieldSpear) {
                    // Next fight is THE HEART (Turn 2 = 67/45 nuke, Turn 3 = 45/67 nuke)!
                    if (ib == 4) relicSetupBonus += 30.0;
                    else if (ib == 3) relicSetupBonus += 22.0;
                    else if (ib == 5) relicSetupBonus -= 4.0;
                } else if (bc.floorNum >= 49) {
                    // Entering Act 3 Boss / Boss 2 / Shield & Spear (Turn 2 big attack!)
                    if (ib == 4) relicSetupBonus += 18.0;
                    else if (ib == 3) relicSetupBonus += 12.0;
                    else if (ib == 5) relicSetupBonus += 4.0;
                } else {
                    if (ib == 4) relicSetupBonus += 9.0;
                    else if (ib == 3) relicSetupBonus += 6.0;
                    else if (ib == 5) relicSetupBonus += 5.0;
                }
            }
            if (bc.player.hasRelic<RelicId::PEN_NIB>()) {
                if (bc.player.penNibCounter == 9 || bc.player.penNibCounter == -1) relicSetupBonus += 5.5;
                else if (bc.player.penNibCounter == 8) relicSetupBonus += 2.5;
            }
            if (bc.player.hasRelic<RelicId::NUNCHAKU>()) {
                if (bc.player.nunchakuCounter == 9) relicSetupBonus += 4.0;
                else if (bc.player.nunchakuCounter == 8) relicSetupBonus += 1.8;
            }
            if (bc.player.hasRelic<RelicId::HAPPY_FLOWER>()) {
                if (bc.player.happyFlowerCounter == 2) relicSetupBonus += 4.5;
                else if (bc.player.happyFlowerCounter == 1) relicSetupBonus += 1.5;
            }
            if (bc.player.hasRelic<RelicId::INK_BOTTLE>()) {
                if (bc.player.inkBottleCounter == 9) relicSetupBonus += 3.5;
                else if (bc.player.inkBottleCounter == 8) relicSetupBonus += 1.5;
            }
            if (bc.player.hasRelic<RelicId::SUNDIAL>() && bc.player.sundialCounter == 2) {
                relicSetupBonus += 2.5;
            }
        }

        double cursePenalty = 0.0;
        if (bc.monsters.monsterCount > 0 && bc.monsters.arr[0].id == MonsterId::WRITHING_MASS && bc.monsters.arr[0].miscInfo != 0) {
            cursePenalty = bc.player.hasRelic<RelicId::OMAMORI>() ? 6.0 : 22.0;
        }
        double stolenGoldPenalty = 0.0;
        if (bc.requiresStolenGoldCheck()) {
            for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                const auto &m = bc.monsters.arr[i];
                if ((m.id == MonsterId::LOOTER || m.id == MonsterId::MUGGER) && m.curHp > 0 &&
                    (m.moveHistory[0] == MMID::LOOTER_ESCAPE || m.moveHistory[0] == MMID::MUGGER_ESCAPE)) {
                    stolenGoldPenalty += m.miscInfo * 0.08;
                }
            }
        }

        const double lizardTailBonus = (!isHeart && bc.player.hasRelic<RelicId::LIZARD_TAIL>()) ? 30.0 : 0.0;
        const double lowHpPenalty = postHp < 20 ? (20 - postHp) * 0.85 : 0.0;
        const double metaBonus = (bc.player.maxHp * 1.45) + (bc.player.gold * 0.06);
        const double effectiveHp = static_cast<double>(postHp) + 0.05 * static_cast<double>(bc.player.curHp);
        const double nnRunBonus = (!isHeart && CombatNN::globalInstance().hasRunNet)
            ? (45.0 * static_cast<double>(CombatNN::globalInstance().evalRunWinProb(bc)))
            : 0.0;
        return 100.0 * (40.0 + effectiveHp - lowHpPenalty + potionScore + lizardTailBonus + relicSetupBonus + metaBonus + nnRunBonus - cursePenalty - stolenGoldPenalty - (bc.turn * 0.01));

    } else {
        const bool couldHaveSpikers = bc.encounter == MonsterEncounter::THREE_SHAPES || bc.encounter == MonsterEncounter::FOUR_SHAPES;
        double energyPenalty = bc.energyWasted * -0.2 * (couldHaveSpikers ? 0 : 1);
        double drawBonus = bc.cardsDrawn * 0.03;
        double aliveScore = bc.monsters.monstersAlive * -4.0;

        // Never reward dying with unused potions; strongly reward chipping down boss HP, killing adds, and surviving multi-turn nukes.
        double heartSetup = 0.0;
        if (isHeart) {
            if (bc.player.hasStatus<PlayerStatus::BARRICADE>()) heartSetup += 2.2;
            if (bc.player.hasStatus<PlayerStatus::FEEL_NO_PAIN>()) heartSetup += 2.2;
            if (bc.player.hasStatus<PlayerStatus::DARK_EMBRACE>()) heartSetup += 2.0;
            if (bc.player.hasStatus<PlayerStatus::CORRUPTION>()) heartSetup += 1.6;
            if (bc.player.hasStatus<PlayerStatus::DEMON_FORM>()) heartSetup += 2.2;
            if (bc.player.strength > 0) heartSetup += std::min(4.0, bc.player.strength * 0.30);
            if (bc.monsters.monsterCount > 0 && bc.monsters.arr[0].strength < 0) {
                heartSetup += std::min(3.5, -bc.monsters.arr[0].strength * 0.45);
            }
        }
        return (1.0 - getNonMinionMonsterCurHpRatio(bc)) * 28.0 + aliveScore + energyPenalty + drawBonus + (bc.turn * 1.5) + heartSetup;
    }
}

struct LayerStruct {
    const search::BattleScumSearcher2::Node *node;
    BattleContext *bc;
    int edgeIdx;
};

typedef std::pair<search::BattleScumSearcher2::Edge, std::unique_ptr<const BattleContext>> EdgeInfo;

std::vector<EdgeInfo> getEdgesForLayer(const search::BattleScumSearcher2 &s, int layerNum) {
    if (layerNum <= 0) {
        return {};
    }

    std::vector<EdgeInfo> layerEdges;

    std::vector<LayerStruct> curStack { {&s.root, new BattleContext(*s.rootState), 0} };

    while (!curStack.empty()) {
        if (curStack.size() == layerNum) {
            for (const auto &edge : curStack.back().node->edges) {
                layerEdges.emplace_back(edge, new BattleContext(*curStack.back().bc));
            }
        }

       // curStack size less than layerNum
       const bool visitedAll = curStack.back().edgeIdx >= curStack.back().node->edges.size();
       if (visitedAll || curStack.size() == layerNum) {
           delete curStack.back().bc;
           curStack.pop_back();
           continue;
       }

        // visit next edge
        auto &nextIdx = curStack.back().edgeIdx;
        const auto action = curStack.back().node->edges[nextIdx].action;

        BattleContext bc(*curStack.back().bc);
        action.execute(bc);

        curStack.push_back( {&curStack.back().node->edges[nextIdx++].node, new BattleContext(bc), 0} );
    }

    return layerEdges;
}

void search::BattleScumSearcher2::printSearchTree(std::ostream &os, int levels) {
    std::vector<std::vector<EdgeInfo>> layerEdges;
    for (int depth = 1; depth <= levels; ++depth) {
        layerEdges.push_back(getEdgesForLayer(*this, depth));
    }

//    auto maxIt = std::max(layerEdges.begin(), layerEdges.end(), [](auto a, auto b) { return a->size() < b->size(); });
//    if (maxIt == layerEdges.end()) {
//        return;
//    }
//    // maxIt points to something
//    const auto maxSize = maxIt->size();
//    constexpr auto edgeWidth = 30;

    for (int depth = 0; depth < levels; ++depth) {
        for (const auto &x : layerEdges[depth]) {
            os << "(" << x.first.node.simulationCount << ")";
            x.first.action.printDesc(os, *x.second) << "\t";
        }
        std::cout << '\n';
    }

}

void search::BattleScumSearcher2::printSearchStack(std::ostream &os, bool skipLast) {
    for (int i = 0; i < actionStack.size(); ++i) {
        const auto &a = actionStack[i];
        os << std::hex << a.bits << '\n';
    }

    os.flush();

//    BattleContext curBc = *rootState;
//    os << "explorationParameter: " << explorationParameter << '\n';
//    os << "bestActionValue: " << bestActionValue << '\n';
//    os << "minActionValue: " << minActionValue << '\n';
//    os << "outcomePlayerHp: " << outcomePlayerHp << '\n';
//    os << "root node:\n";
//    os << curBc << "\n";
//
//    for (int i = 0; i < actionStack.size(); ++i) {
//        if (i < searchStack.size()) {
//            const auto &n = searchStack[i];
//            os << i << " nodeSearched: " << n->simulationCount << " { ";
//            for (const auto &edge : n->edges) {
//                os << "(" << edge.node.simulationCount << ")";
//                edge.action.printDesc(os, curBc) << " ";
//            }
//            os << "}\n";
//        }
//
//        const auto &a = actionStack[i];
//        os << i << " actionTaken: ";
//        a.printDesc(os, curBc) << '\n';
//
//        if (skipLast && (i + 1 >= actionStack.size())) {
//            break;
//        }
//
//        a.execute(curBc);
//        os << curBc << '\n';
//    }
//
//    os.flush();
}
