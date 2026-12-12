//
// Created by keega on 9/17/2021.
//

#ifndef STS_LIGHTSPEED_BATTLESCUMSEARCHER2_H
#define STS_LIGHTSPEED_BATTLESCUMSEARCHER2_H

#include "sim/search/Action.h"
#include "sim/search/CombatNN.h"
#include "sim/search/GpuMcts.h"

#include <functional>
#include <memory>
#include <random>
#include <iostream>
#include <limits>

namespace sts::search {

    typedef std::function<double (const BattleContext&)> EvalFnc;

    // to find a solution to a battle with tree pruning
    struct BattleScumSearcher2 {
        class Edge;
        struct TTEntry {
            std::uint64_t key = 0;
            double maxEval = -1e18;
            double evalSum = 0.0;
            std::int32_t visits = 0;
        };

        struct Node {
            std::int64_t simulationCount = 0;
            double evaluationSum = 0;
            double maxEvaluation = -1e18;
            std::uint64_t stateHash = 0;
            float nnValue = -1.0f;
            float nnRunValue = -1.0f;
            std::int32_t virtualLoss = 0;
            std::vector<Edge> edges;
        };

        struct Edge {
            Action action;
            float prior = 0.0f;
            Node node;
        };

        static constexpr std::size_t TT_SIZE = 1 << 14;
        static constexpr std::size_t TT_MASK = TT_SIZE - 1;

        std::unique_ptr<const BattleContext> rootState;
        Node root;
        std::vector<TTEntry> tt;

        EvalFnc evalFnc;
        double explorationParameter = 1.35;

        double bestActionValue = -1e18;
        double minActionValue = 1e18;
        int outcomePlayerHp = 0;
        int outcomeEndPotions = 0;

        std::vector<Action> bestActionSequence;
        std::default_random_engine randGen;

        std::vector<Node*> searchStack;
        std::vector<Action> actionStack;

        explicit BattleScumSearcher2(const BattleContext &bc, EvalFnc evalFnc=&evaluateEndState);

        // public methods
        void search(int64_t simulations);
        void searchBatchedGpu(int64_t simulations, int batchSize = 16);
        void step();

        // private helpers
        static std::uint64_t hashBattleState(const BattleContext &bc);
        const TTEntry* ttLookup(std::uint64_t key) const;
        void ttUpdate(std::uint64_t key, double eval);
        void updateFromPlayout(const std::vector<Node*> &stack, const std::vector<Action> &actionStack, const BattleContext &endState);
        [[nodiscard]] bool isTerminalState(const BattleContext &bc) const;

        double evaluateEdge(const Node &parent, int edgeIdx);
        int selectBestEdgeToSearch(const Node &cur);
        int selectFirstActionForLeafNode(const Node &leafNode);

        void playoutRandom(BattleContext &state, std::vector<Action> &actionStack);

        void enumerateActionsForNode(Node &node, const BattleContext &bc, bool computePriors = false);
        void enumerateCardActions(Node &node, const BattleContext &bc);
        void enumeratePotionActions(Node &node, const BattleContext &bc);
        void enumerateCardSelectActions(Node &node, const BattleContext &bc);
        static double evaluateEndState(const BattleContext &bc);

        void printSearchTree(std::ostream &os, int levels);
        void printSearchStack(std::ostream &os, bool skipLast=false);
    };

    extern thread_local BattleScumSearcher2 *g_debug_scum_search;

}


#endif //STS_LIGHTSPEED_BATTLESCUMSEARCHER2_H
