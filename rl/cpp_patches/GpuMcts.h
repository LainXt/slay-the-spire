#ifndef STS_LIGHTSPEED_GPU_MCTS_H
#define STS_LIGHTSPEED_GPU_MCTS_H

#include "combat/BattleContext.h"
#include "sim/search/Action.h"
#include "sim/search/CombatNN.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace sts::search {

struct GpuPackedSchema {
    static constexpr int G_DIM = 64;
    static constexpr int MAX_HAND = 10;
    static constexpr int HAND_META_DIM = 4;
    static constexpr int MAX_DRAW = 24;
    static constexpr int MAX_DISCARD = 24;
    static constexpr int MAX_EXHAUST = 16;
    static constexpr int MAX_MONSTERS = 5;
    static constexpr int MON_DIM = 14;
    static constexpr int MAX_ACTIONS = 24;
    static constexpr int A_DIM = 32;

    static constexpr int INT_ROW_DIM =
        MAX_HAND + MAX_DRAW + MAX_DISCARD + MAX_EXHAUST + MAX_MONSTERS + MAX_ACTIONS + 1; // 104
    static constexpr int FLOAT_ROW_DIM =
        G_DIM + MAX_HAND * HAND_META_DIM + MAX_MONSTERS * MON_DIM + MAX_ACTIONS * A_DIM;  // 942
    static constexpr int OUT_ROW_DIM = MAX_ACTIONS + 2;                                   // 26
};

inline void extractGpuPackedRow(
        const sts::BattleContext &bc,
        const std::vector<Action> &actions,
        std::int32_t *intOut,
        float *floatOut) {
    std::memset(intOut, 0, sizeof(std::int32_t) * GpuPackedSchema::INT_ROW_DIM);
    std::memset(floatOut, 0, sizeof(float) * GpuPackedSchema::FLOAT_ROW_DIM);

    // 1. Global features [0..63]
    std::array<float, CombatNN::G_DIM> g;
    CombatNN::extractGlobalFeatures(bc, g);
    std::memcpy(floatOut, g.data(), sizeof(float) * GpuPackedSchema::G_DIM);

    // 2. Hand IDs [0..9] + Hand meta [64..103]
    const int nHand = std::min(bc.cards.cardsInHand, GpuPackedSchema::MAX_HAND);
    float *hMeta = floatOut + 64;
    for (int i = 0; i < nHand; ++i) {
        const auto &c = bc.cards.hand[i];
        intOut[i] = static_cast<std::int32_t>(c.id) + 1;
        const int effCost = c.isFreeToPlay(bc) ? 0 : std::max(0, static_cast<int>(c.costForTurn));
        hMeta[i * 4 + 0] = std::min(1.5f, effCost / 3.0f);
        hMeta[i * 4 + 1] = c.isUpgraded() ? 1.0f : 0.0f;
        hMeta[i * 4 + 2] = c.doesExhaust() ? 1.0f : 0.0f;
        hMeta[i * 4 + 3] = c.canUseOnAnyTarget(bc) ? 1.0f : 0.0f;
    }

    // 3. Draw [10..33], Discard [34..57], Exhaust [58..73] card multisets
    const int nDraw = std::min<int>(static_cast<int>(bc.cards.drawPile.size()), GpuPackedSchema::MAX_DRAW);
    for (int i = 0; i < nDraw; ++i) {
        intOut[10 + i] = static_cast<std::int32_t>(bc.cards.drawPile[i].id) + 1;
    }
    const int nDisc = std::min<int>(static_cast<int>(bc.cards.discardPile.size()), GpuPackedSchema::MAX_DISCARD);
    for (int i = 0; i < nDisc; ++i) {
        intOut[34 + i] = static_cast<std::int32_t>(bc.cards.discardPile[i].id) + 1;
    }
    const int nExh = std::min<int>(static_cast<int>(bc.cards.exhaustPile.size()), GpuPackedSchema::MAX_EXHAUST);
    for (int i = 0; i < nExh; ++i) {
        intOut[58 + i] = static_cast<std::int32_t>(bc.cards.exhaustPile[i].id) + 1;
    }

    // 4. Monsters [74..78] + Monster features [104..173]
    const int nMon = std::min(bc.monsters.monsterCount, GpuPackedSchema::MAX_MONSTERS);
    float *mF = floatOut + 104;
    for (int i = 0; i < nMon; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.isAlive()) continue;
        intOut[74 + i] = static_cast<std::int32_t>(m.id) + 1;
        float *row = mF + i * GpuPackedSchema::MON_DIM;
        row[0] = 1.0f;
        row[1] = std::min(4.0f, m.curHp / 200.0f);
        row[2] = static_cast<float>(m.curHp) / std::max(1, m.maxHp);
        row[3] = std::min(3.0f, m.block / 50.0f);
        row[4] = m.isAttacking() ? 1.0f : 0.0f;
        if (m.isAttacking()) {
            const auto info = m.getMoveBaseDamage(bc);
            const int perHit = std::max(0, m.calculateDamageToPlayer(bc, info.damage));
            const int hits = std::max(1, info.attackCount);
            row[5] = std::min(3.0f, (perHit * hits) / 60.0f);
            row[6] = std::min(2.0f, hits / 6.0f);
        }
        row[7] = std::clamp(m.strength / 10.0f, -2.0f, 4.0f);
        row[8] = std::min(2.0f, m.vulnerable / 5.0f);
        row[9] = std::min(2.0f, m.weak / 5.0f);
        row[10] = std::min(1.5f, m.artifact / 3.0f);
        row[11] = std::min(1.5f, m.uniquePower1 / 200.0f);
        int special = 0;
        if (m.hasStatus<MS::TIME_WARP>()) special = m.getStatus<MS::TIME_WARP>() + 1;
        else if (m.hasStatus<MS::ENRAGE>()) special = 10;
        else if (m.hasStatus<MS::CURIOSITY>()) special = 11;
        else if (m.hasStatus<MS::ASLEEP>()) special = 12;
        row[12] = special / 12.0f;
        row[13] = m.isTargetable() ? 1.0f : 0.0f;
    }

    // 5. Actions [79..102], act_cnt [103], act_f [174..941]
    const int nAct = std::min<int>(static_cast<int>(actions.size()), GpuPackedSchema::MAX_ACTIONS);
    intOut[103] = std::max(1, nAct);
    float *aF = floatOut + 174;
    std::array<float, CombatNN::A_DIM> af;
    for (int k = 0; k < nAct; ++k) {
        const auto &a = actions[k];
        if (a.getActionType() == ActionType::CARD) {
            const int hIdx = a.getSourceIdx();
            if (hIdx >= 0 && hIdx < bc.cards.cardsInHand) {
                intOut[79 + k] = static_cast<std::int32_t>(bc.cards.hand[hIdx].id) + 1;
            }
        }
        CombatNN::extractActionFeatures(bc, a, af);
        std::memcpy(aF + k * GpuPackedSchema::A_DIM, af.data(), sizeof(float) * GpuPackedSchema::A_DIM);
    }
}

// Thread-safe broker connecting up to 16 parallel C++ MCTS worker threads to 1 RTX 4060 GPU server thread.
struct GpuBatchBroker {
    struct Job {
        const std::int32_t *ints = nullptr;
        const float *floats = nullptr;
        float *out = nullptr;
        int count = 0;
        bool done = false;
        bool ok = false;
        std::mutex mtx;
        std::condition_variable cv;
    };

    struct DispatchedBatch {
        std::vector<Job *> jobs;
        int totalRows = 0;
    };

    std::mutex mtx;
    std::condition_variable cvWork;
    std::deque<Job *> queue;
    int queuedRows = 0;
    std::atomic<bool> active{false};
    bool stopping = false;

    std::mutex dispMtx;
    std::uint64_t nextToken = 1;
    std::vector<std::pair<std::uint64_t, DispatchedBatch>> inFlight;

    static GpuBatchBroker &global() {
        static GpuBatchBroker inst;
        return inst;
    }

    bool isActive() const {
        return active.load(std::memory_order_acquire);
    }

    void start() {
        std::lock_guard<std::mutex> lk(mtx);
        stopping = false;
        active.store(true, std::memory_order_release);
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stopping = true;
            active.store(false, std::memory_order_release);
            while (!queue.empty()) {
                Job *j = queue.front();
                queue.pop_front();
                std::lock_guard<std::mutex> jlk(j->mtx);
                j->ok = false;
                j->done = true;
                j->cv.notify_one();
            }
            queuedRows = 0;
        }
        cvWork.notify_all();
    }

    bool submitAndWait(const std::int32_t *ints, const float *floats, float *out, int count) {
        if (!isActive() || count <= 0) return false;
        Job job;
        job.ints = ints;
        job.floats = floats;
        job.out = out;
        job.count = count;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (!active.load(std::memory_order_relaxed) || stopping) return false;
            queue.push_back(&job);
            queuedRows += count;
        }
        cvWork.notify_one();
        std::unique_lock<std::mutex> jlk(job.mtx);
        job.cv.wait(jlk, [&]() { return job.done; });
        return job.ok;
    }

    // Called by the dedicated Python GPU server thread (with GIL released during wait!).
    // Returns token=0 if no work arrived before timeout or broker stopped.
    std::uint64_t pollBatch(
            int maxBatch,
            int targetBatch,
            double maxWaitMs,
            std::vector<std::int32_t> &intsBuf,
            std::vector<float> &floatsBuf,
            int &outRows) {
        outRows = 0;
        DispatchedBatch batch;
        {
            std::unique_lock<std::mutex> lk(mtx);
            if (stopping) return 0;
            if (queuedRows == 0) {
                cvWork.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                    return stopping || queuedRows > 0;
                });
            }
            if (stopping || queuedRows == 0) return 0;
            // Briefly coalesce concurrent worker threads up to targetBatch for high RTX 4060 Tensor Core utilization!
            if (queuedRows < targetBatch && maxWaitMs > 0.0) {
                const auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::microseconds(static_cast<int>(maxWaitMs * 1000.0));
                cvWork.wait_until(lk, deadline, [&]() {
                    return stopping || queuedRows >= targetBatch;
                });
            }
            if (stopping || queuedRows == 0) return 0;

            while (!queue.empty()) {
                Job *j = queue.front();
                if (batch.totalRows > 0 && batch.totalRows + j->count > maxBatch) {
                    break;
                }
                queue.pop_front();
                queuedRows -= j->count;
                batch.jobs.push_back(j);
                batch.totalRows += j->count;
                if (batch.totalRows >= maxBatch) break;
            }
        }
        if (batch.totalRows == 0) return 0;

        intsBuf.resize(static_cast<std::size_t>(batch.totalRows) * GpuPackedSchema::INT_ROW_DIM);
        floatsBuf.resize(static_cast<std::size_t>(batch.totalRows) * GpuPackedSchema::FLOAT_ROW_DIM);
        int rowOff = 0;
        for (Job *j : batch.jobs) {
            std::memcpy(
                intsBuf.data() + static_cast<std::size_t>(rowOff) * GpuPackedSchema::INT_ROW_DIM,
                j->ints,
                sizeof(std::int32_t) * static_cast<std::size_t>(j->count) * GpuPackedSchema::INT_ROW_DIM);
            std::memcpy(
                floatsBuf.data() + static_cast<std::size_t>(rowOff) * GpuPackedSchema::FLOAT_ROW_DIM,
                j->floats,
                sizeof(float) * static_cast<std::size_t>(j->count) * GpuPackedSchema::FLOAT_ROW_DIM);
            rowOff += j->count;
        }
        outRows = batch.totalRows;

        std::uint64_t tok = 0;
        {
            std::lock_guard<std::mutex> dlk(dispMtx);
            tok = nextToken++;
            inFlight.emplace_back(tok, std::move(batch));
        }
        return tok;
    }

    void completeBatch(std::uint64_t token, const float *outData, int rows) {
        DispatchedBatch batch;
        bool found = false;
        {
            std::lock_guard<std::mutex> dlk(dispMtx);
            for (auto it = inFlight.begin(); it != inFlight.end(); ++it) {
                if (it->first == token) {
                    batch = std::move(it->second);
                    inFlight.erase(it);
                    found = true;
                    break;
                }
            }
        }
        if (!found) return;
        int rowOff = 0;
        const bool valid = (outData != nullptr && rows >= batch.totalRows);
        for (Job *j : batch.jobs) {
            if (valid) {
                std::memcpy(
                    j->out,
                    outData + static_cast<std::size_t>(rowOff) * GpuPackedSchema::OUT_ROW_DIM,
                    sizeof(float) * static_cast<std::size_t>(j->count) * GpuPackedSchema::OUT_ROW_DIM);
            }
            rowOff += j->count;
            std::lock_guard<std::mutex> jlk(j->mtx);
            j->ok = valid;
            j->done = true;
            j->cv.notify_one();
        }
    }
};

} // namespace sts::search

#endif // STS_LIGHTSPEED_GPU_MCTS_H
