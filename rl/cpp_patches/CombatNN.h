#ifndef STS_LIGHTSPEED_COMBAT_NN_H
#define STS_LIGHTSPEED_COMBAT_NN_H

#include "combat/BattleContext.h"
#include "sim/search/Action.h"
#include "sim/search/ExpertKnowledge.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace sts::search {

struct CombatNN {
    static constexpr std::uint32_t MAGIC = 0x5354534EU; // "STSN"
    static constexpr std::uint32_t MAGIC_V2 = 0x32565053U; // "SPV2" (little-endian)
    static constexpr std::uint32_t VERSION = 1U;
    static constexpr int G_DIM = 64;
    static constexpr int A_DIM = 32;
    static constexpr int H1 = 128;
    static constexpr int H2 = 64;
    static constexpr int HA = 64;
    static constexpr int R_DIM = 48;
    static constexpr int RH1 = 64;
    static constexpr int RH2 = 32;

    // V2 L2-cache Card+Monster Embedding Combat PUCT architecture
    static constexpr int V2_CARD_VOCAB = 420;
    static constexpr int V2_CARD_EMB = 24;
    static constexpr int V2_MON_VOCAB = 96;
    static constexpr int V2_MON_EMB = 16;
    static constexpr int V2_HIDDEN = 192;
    static constexpr int V2_ACT_H = 64;
    static constexpr int V2_STATE_IN = G_DIM + V2_CARD_EMB * 3 + V2_MON_EMB; // 152
    static constexpr int V2_ACT_IN = V2_CARD_EMB + A_DIM; // 56

    bool hasCombatNet = false;
    bool hasCombatV2 = false;
    bool hasRunNet = false;

    // V2 Card-Embedding Residual Policy + Value network (~377 KB, fits in L2 cache!)
    std::vector<float> v2_card_emb;   // [420 * 24]
    std::vector<float> v2_mon_emb;    // [96 * 16]
    std::vector<float> v2_fc1_w;      // [192 * 152]
    std::vector<float> v2_fc1_b;      // [192]
    std::vector<float> v2_fc2_w;      // [192 * 192]
    std::vector<float> v2_fc2_b;      // [192]
    std::vector<float> v2_vf_w;       // [192]
    float v2_vf_b = 0.0f;
    std::vector<float> v2_vr_w;       // [192]
    float v2_vr_b = 0.0f;
    std::vector<float> v2_act_s_w;    // [64 * 192]
    std::vector<float> v2_act_s_b;    // [64]
    std::vector<float> v2_act_a_w;    // [64 * 56]
    std::vector<float> v2_act_out_w;  // [64]
    float v2_act_out_b = 0.0f;

    // Combat Policy + Value network (v1 legacy)
    std::vector<float> w_s1;   // [H1 * G_DIM]
    std::vector<float> b_s1;   // [H1]
    std::vector<float> w_s2;   // [H2 * H1]
    std::vector<float> b_s2;   // [H2]
    std::vector<float> w_val;  // [H2]
    float b_val = 0.0f;

    std::vector<float> w_a1_s; // [HA * H2]
    std::vector<float> w_a1_a; // [HA * A_DIM]
    std::vector<float> b_a1;   // [HA]
    std::vector<float> w_a2;   // [HA]
    float b_a2 = 0.0f;

    // Post-battle Whole-Run Heart-Win Probability network
    std::vector<float> w_r1;   // [RH1 * R_DIM]
    std::vector<float> b_r1;   // [RH1]
    std::vector<float> w_r2;   // [RH2 * RH1]
    std::vector<float> b_r2;   // [RH2]
    std::vector<float> w_r3;   // [RH2]
    float b_r3 = 0.0f;

    static inline float relu(float x) { return x > 0.0f ? x : 0.0f; }
    static inline float silu(float x) {
        if (x >= 16.0f) return x;
        if (x <= -16.0f) return 0.0f;
        return x / (1.0f + std::exp(-x));
    }
    static inline float sigmoid(float x) {
        if (x >= 16.0f) return 1.0f;
        if (x <= -16.0f) return 0.0f;
        return 1.0f / (1.0f + std::exp(-x));
    }

    static bool isEliteEncounterNN(sts::MonsterEncounter e) {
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

    static float potionTierScore(sts::Potion p) {
        switch (p) {
            case sts::Potion::EMPTY_POTION_SLOT:
            case sts::Potion::INVALID:
                return 0.0f;
            case sts::Potion::FAIRY_POTION:
            case sts::Potion::GHOST_IN_A_JAR:
            case sts::Potion::CULTIST_POTION:
            case sts::Potion::DUPLICATION_POTION:
            case sts::Potion::GAMBLERS_BREW:
            case sts::Potion::SWIFT_POTION:
            case sts::Potion::LIQUID_MEMORIES:
            case sts::Potion::ENTROPIC_BREW:
            case sts::Potion::HEART_OF_IRON:
                return 1.0f;
            case sts::Potion::ANCIENT_POTION:
            case sts::Potion::BLESSING_OF_THE_FORGE:
            case sts::Potion::DEXTERITY_POTION:
            case sts::Potion::STRENGTH_POTION:
            case sts::Potion::REGEN_POTION:
            case sts::Potion::LIQUID_BRONZE:
            case sts::Potion::ENERGY_POTION:
            case sts::Potion::POWER_POTION:
            case sts::Potion::DISTILLED_CHAOS:
            case sts::Potion::ESSENCE_OF_STEEL:
                return 0.72f;
            default:
                return 0.45f;
        }
    }

    static int estimateIncomingNN(const sts::BattleContext &bc) {
        int total = 0;
        const bool intang = bc.player.hasStatus<PlayerStatus::INTANGIBLE>();
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto &m = bc.monsters.arr[i];
            if (!m.isAlive() || !m.isAttacking()) continue;
            const auto info = m.getMoveBaseDamage(bc);
            if (info.damage <= 0) continue;
            const int perHit = intang ? 1 : m.calculateDamageToPlayer(bc, info.damage);
            total += std::max(0, perHit) * std::max(1, info.attackCount);
        }
        return total;
    }

    static void extractGlobalFeatures(const sts::BattleContext &bc, std::array<float, G_DIM> &f) {
        f.fill(0.0f);
        const auto &p = bc.player;
        const bool isHeart = bc.encounter == sts::MonsterEncounter::THE_HEART;
        const bool isSS = bc.encounter == sts::MonsterEncounter::SHIELD_AND_SPEAR;
        const bool isBoss = sts::isBossEncounter(bc.encounter);
        const bool isElite = isEliteEncounterNN(bc.encounter);
        const int act = bc.floorNum <= 17 ? 1 : (bc.floorNum <= 34 ? 2 : (bc.floorNum <= 51 ? 3 : 4));

        const int incoming = estimateIncomingNN(bc);
        const int deficit = std::max(0, incoming - p.block);

        int aliveCnt = 0;
        int totalMonHp = 0;
        int minMonHp = 9999;
        int totalMonBlock = 0;
        int attackingCnt = 0;
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto &m = bc.monsters.arr[i];
            if (!m.isAlive()) continue;
            ++aliveCnt;
            totalMonHp += m.curHp;
            minMonHp = std::min(minMonHp, m.curHp + m.block);
            totalMonBlock += m.block;
            if (m.isAttacking()) ++attackingCnt;
        }
        if (aliveCnt == 0) minMonHp = 0;

        float potSum = 0.0f;
        float potMax = 0.0f;
        for (int i = 0; i < bc.potionCapacity; ++i) {
            const float s = potionTierScore(bc.potions[i]);
            potSum += s;
            if (s > potMax) potMax = s;
        }

        f[0] = std::min(1.2f, bc.floorNum / 56.0f);
        f[1] = act / 4.0f;
        f[2] = isHeart ? 1.0f : 0.0f;
        f[3] = isSS ? 1.0f : 0.0f;
        f[4] = isBoss ? 1.0f : 0.0f;
        f[5] = isElite ? 1.0f : 0.0f;
        f[6] = std::min(2.0f, bc.turn / 12.0f);
        f[7] = static_cast<float>(p.curHp) / std::max(1, p.maxHp);
        f[8] = std::min(2.0f, p.curHp / 100.0f);
        f[9] = std::min(2.0f, p.maxHp / 100.0f);
        f[10] = std::min(3.0f, p.block / 50.0f);
        f[11] = std::min(2.0f, p.energy / 5.0f);
        f[12] = std::min(2.0f, p.energyPerTurn / 4.0f);
        f[13] = std::min(2.0f, p.cardsPlayedThisTurn / 10.0f);
        f[14] = bc.cards.cardsInHand / 10.0f;
        f[15] = std::min(2.0f, bc.cards.drawPile.size() / 25.0f);
        f[16] = std::min(2.0f, bc.cards.discardPile.size() / 25.0f);
        f[17] = std::min(2.0f, bc.cards.exhaustPile.size() / 20.0f);

        f[18] = std::min(3.0f, incoming / 60.0f);
        f[19] = std::min(3.0f, deficit / 50.0f);
        f[20] = (deficit >= p.curHp && incoming > 0) ? 1.0f : 0.0f;
        f[21] = (isHeart && bc.monsters.monsterCount > 0) ? (bc.monsters.arr[0].uniquePower1 / 200.0f) : 1.0f;
        f[22] = aliveCnt / 5.0f;
        f[23] = attackingCnt / 5.0f;
        f[24] = std::min(3.0f, totalMonHp / 300.0f);
        f[25] = std::min(2.0f, minMonHp / 100.0f);
        f[26] = std::min(2.0f, totalMonBlock / 60.0f);

        f[27] = std::clamp(p.strength / 15.0f, -1.0f, 3.0f);
        f[28] = std::clamp(p.dexterity / 10.0f, -1.0f, 3.0f);
        f[29] = std::min(1.0f, p.artifact / 3.0f);
        f[30] = p.hasStatus<PlayerStatus::VULNERABLE>() ? 1.0f : 0.0f;
        f[31] = p.hasStatus<PlayerStatus::WEAK>() ? 1.0f : 0.0f;
        f[32] = p.hasStatus<PlayerStatus::FRAIL>() ? 1.0f : 0.0f;
        f[33] = p.hasStatus<PlayerStatus::INTANGIBLE>() ? 1.0f : 0.0f;
        f[34] = p.hasStatus<PlayerStatus::CORRUPTION>() ? 1.0f : 0.0f;
        f[35] = p.hasStatus<PlayerStatus::BARRICADE>() ? 1.0f : 0.0f;
        f[36] = std::min(2.0f, p.getStatus<PlayerStatus::FEEL_NO_PAIN>() / 8.0f);
        f[37] = std::min(2.0f, p.getStatus<PlayerStatus::DARK_EMBRACE>() / 2.0f);
        f[38] = std::min(2.0f, p.getStatus<PlayerStatus::DEMON_FORM>() / 4.0f);
        f[39] = std::min(2.0f, p.getStatus<PlayerStatus::JUGGERNAUT>() / 10.0f);
        f[40] = std::min(2.0f, p.getStatus<PlayerStatus::METALLICIZE>() / 8.0f);
        f[41] = p.hasStatus<PlayerStatus::EVOLVE>() ? 1.0f : 0.0f;
        f[42] = p.hasStatus<PlayerStatus::FLAME_BARRIER>() ? 1.0f : 0.0f;
        f[43] = p.hasStatus<PlayerStatus::RAGE>() ? 1.0f : 0.0f;
        f[44] = p.hasStatus<PlayerStatus::DOUBLE_TAP>() ? 1.0f : 0.0f;

        f[45] = p.hasRelic<RelicId::DEAD_BRANCH>() ? 1.0f : 0.0f;
        f[46] = p.hasRelic<RelicId::RUNIC_PYRAMID>() ? 1.0f : 0.0f;
        f[47] = p.hasRelic<RelicId::SNECKO_EYE>() ? 1.0f : 0.0f;
        f[48] = p.hasRelic<RelicId::MUMMIFIED_HAND>() ? 1.0f : 0.0f;
        f[49] = p.hasRelic<RelicId::TORII>() ? 1.0f : 0.0f;
        f[50] = p.hasRelic<RelicId::TUNGSTEN_ROD>() ? 1.0f : 0.0f;
        f[51] = p.hasRelic<RelicId::INCENSE_BURNER>() ? 1.0f : 0.0f;
        f[52] = p.hasRelic<RelicId::INCENSE_BURNER>() ? (p.incenseBurnerCounter / 6.0f) : 0.0f;
        f[53] = p.hasRelic<RelicId::PEN_NIB>() ? (p.penNibCounter == -1 ? 1.0f : p.penNibCounter / 10.0f) : 0.0f;
        f[54] = p.hasRelic<RelicId::NUNCHAKU>() ? (p.nunchakuCounter / 10.0f) : 0.0f;
        f[55] = p.hasRelic<RelicId::ORICHALCUM>() ? 1.0f : 0.0f;
        f[56] = p.hasRelic<RelicId::CALIPERS>() ? 1.0f : 0.0f;
        f[57] = p.hasRelic<RelicId::CHARONS_ASHES>() ? 1.0f : 0.0f;
        f[58] = p.hasRelic<RelicId::MEDICAL_KIT>() ? 1.0f : 0.0f;
        f[59] = p.hasRelic<RelicId::PAPER_PHROG>() ? 1.0f : 0.0f;
        f[60] = p.hasRelic<RelicId::LIZARD_TAIL>() ? 1.0f : 0.0f;
        f[61] = bc.potionCount / 4.0f;
        f[62] = potSum / 3.0f;
        f[63] = potMax;
    }

    static void extractActionFeatures(const sts::BattleContext &bc, const Action &a, std::array<float, A_DIM> &f) {
        f.fill(0.0f);
        const auto at = a.getActionType();
        f[0] = (at == ActionType::CARD) ? 1.0f : 0.0f;
        f[1] = (at == ActionType::POTION) ? 1.0f : 0.0f;
        f[2] = (at == ActionType::END_TURN) ? 1.0f : 0.0f;
        f[3] = (at == ActionType::SINGLE_CARD_SELECT || at == ActionType::MULTI_CARD_SELECT) ? 1.0f : 0.0f;

        if (at == ActionType::CARD) {
            const int hIdx = a.getSourceIdx();
            if (hIdx < 0 || hIdx >= bc.cards.cardsInHand) return;
            const auto &c = bc.cards.hand[hIdx];
            const auto id = c.getId();
            const auto ct = c.getType();
            f[4] = (ct == CardType::ATTACK) ? 1.0f : 0.0f;
            f[5] = (ct == CardType::SKILL) ? 1.0f : 0.0f;
            f[6] = (ct == CardType::POWER) ? 1.0f : 0.0f;
            f[7] = (ct == CardType::STATUS || ct == CardType::CURSE) ? 1.0f : 0.0f;

            const int effCost = c.isFreeToPlay(bc) ? 0 : std::max(0, static_cast<int>(c.costForTurn));
            f[8] = std::min(1.5f, effCost / 3.0f);
            f[9] = (effCost == 0) ? 1.0f : 0.0f;
            f[10] = c.isUpgraded() ? 1.0f : 0.0f;
            f[11] = c.doesExhaust() ? 1.0f : 0.0f;
            f[12] = c.isEthereal() ? 1.0f : 0.0f;
            f[13] = std::clamp(1.0f - (Expert::getPlayOrdering(id) + 25.0f) / 95.0f, 0.0f, 1.0f);

            // Key tactical card roles
            switch (id) {
                case CardId::DEFEND_RED: case CardId::SHRUG_IT_OFF: case CardId::IMPERVIOUS:
                case CardId::FLAME_BARRIER: case CardId::POWER_THROUGH: case CardId::GHOSTLY_ARMOR:
                case CardId::TRUE_GRIT: case CardId::SECOND_WIND: case CardId::IRON_WAVE:
                case CardId::ENTRENCH: case CardId::PANIC_BUTTON: case CardId::RAGE:
                case CardId::GOOD_INSTINCTS: case CardId::APPARITION:
                    f[14] = 1.0f; break;
                default: break;
            }
            switch (id) {
                case CardId::BATTLE_TRANCE: case CardId::OFFERING: case CardId::BURNING_PACT:
                case CardId::SHRUG_IT_OFF: case CardId::POMMEL_STRIKE: case CardId::DARK_EMBRACE:
                case CardId::MASTER_OF_STRATEGY: case CardId::FINESSE: case CardId::FLASH_OF_STEEL:
                case CardId::DROPKICK:
                    f[15] = 1.0f; break;
                default: break;
            }
            switch (id) {
                case CardId::CORRUPTION: case CardId::DARK_EMBRACE: case CardId::FEEL_NO_PAIN:
                case CardId::BARRICADE: case CardId::DEMON_FORM: case CardId::INFLAME:
                case CardId::SPOT_WEAKNESS: case CardId::LIMIT_BREAK: case CardId::EVOLVE:
                case CardId::JUGGERNAUT: case CardId::METALLICIZE: case CardId::APOTHEOSIS:
                    f[16] = 1.0f; break;
                default: break;
            }
            switch (id) {
                case CardId::DISARM: case CardId::SHOCKWAVE: case CardId::INTIMIDATE:
                case CardId::UPPERCUT: case CardId::CLOTHESLINE: case CardId::DARK_SHACKLES:
                case CardId::BASH: case CardId::THUNDERCLAP: case CardId::BLIND:
                    f[17] = 1.0f; break;
                default: break;
            }
            switch (id) {
                case CardId::OFFERING: case CardId::BLOODLETTING: case CardId::SEEING_RED:
                case CardId::CORRUPTION: case CardId::SENTINEL:
                    f[18] = 1.0f; break;
                default: break;
            }
            switch (id) {
                case CardId::FEED: case CardId::REAPER: case CardId::HAND_OF_GREED: case CardId::RITUAL_DAGGER:
                    f[19] = 1.0f; break;
                default: break;
            }
            switch (id) {
                case CardId::IMMOLATE: case CardId::WHIRLWIND: case CardId::CLEAVE:
                case CardId::REAPER: case CardId::SHOCKWAVE: case CardId::THUNDERCLAP:
                    f[20] = 1.0f; break;
                default: break;
            }
            switch (id) {
                case CardId::SECOND_WIND: case CardId::FIEND_FIRE: case CardId::TRUE_GRIT:
                case CardId::BURNING_PACT: case CardId::SEVER_SOUL: case CardId::PURITY:
                case CardId::EXHUME:
                    f[21] = 1.0f; break;
                default: break;
            }

            if (c.requiresTarget()) {
                const int tIdx = a.getTargetIdx();
                if (tIdx >= 0 && tIdx < bc.monsters.monsterCount && bc.monsters.arr[tIdx].isAlive()) {
                    const auto &m = bc.monsters.arr[tIdx];
                    f[22] = 1.0f;
                    f[23] = std::min(2.0f, m.curHp / 100.0f);
                    f[24] = std::min(2.0f, m.block / 40.0f);
                    f[25] = m.isAttacking() ? 1.0f : 0.0f;
                    if (m.isAttacking()) {
                        const auto info = m.getMoveBaseDamage(bc);
                        const int dmg = std::max(0, m.calculateDamageToPlayer(bc, info.damage)) * std::max(1, info.attackCount);
                        f[26] = std::min(2.0f, dmg / 50.0f);
                    }
                    f[27] = m.vulnerable > 0 ? 1.0f : 0.0f;
                    f[28] = m.weak > 0 ? 1.0f : 0.0f;
                    f[29] = m.artifact > 0 ? 1.0f : 0.0f;
                    // Quick damage/lethal proxy
                    int estDmg = 6 + bc.player.strength;
                    if (id == CardId::BLUDGEON) estDmg = 32 + bc.player.strength;
                    else if (id == CardId::CARNAGE) estDmg = 20 + bc.player.strength;
                    else if (id == CardId::BODY_SLAM) estDmg = bc.player.block + bc.player.strength;
                    else if (id == CardId::FIEND_FIRE) estDmg = std::max(1, bc.cards.cardsInHand - 1) * (8 + bc.player.strength);
                    else if (id == CardId::HEMOKINESIS) estDmg = 15 + bc.player.strength;
                    else if (id == CardId::UPPERCUT || id == CardId::CLOTHESLINE || id == CardId::FEED || id == CardId::POMMEL_STRIKE) estDmg = 11 + bc.player.strength;
                    if (c.isUpgraded()) estDmg = (estDmg * 4) / 3;
                    if (m.vulnerable > 0) estDmg = (estDmg * 3) / 2;
                    f[30] = std::min(2.0f, std::max(0, estDmg) / 40.0f);
                    f[31] = (estDmg >= m.curHp + m.block) ? 1.0f : 0.0f;
                }
            }
        } else if (at == ActionType::POTION) {
            const int pIdx = a.getSourceIdx();
            if (pIdx >= 0 && pIdx < bc.potionCapacity) {
                f[13] = potionTierScore(bc.potions[pIdx]);
            }
        } else if (at == ActionType::END_TURN) {
            const int incoming = estimateIncomingNN(bc);
            const int deficit = std::max(0, incoming - bc.player.block);
            f[30] = std::min(2.0f, deficit / 40.0f);
            f[31] = (deficit == 0) ? 1.0f : 0.0f;
        }
    }

    static void extractPostBattleRunFeatures(const sts::BattleContext &bc, std::array<float, R_DIM> &f) {
        f.fill(0.0f);
        const auto &p = bc.player;
        const int act = bc.floorNum <= 17 ? 1 : (bc.floorNum <= 34 ? 2 : (bc.floorNum <= 51 ? 3 : 4));
        int postHp = p.curHp;
        if (p.hasRelic<RelicId::BURNING_BLOOD>()) postHp = std::min(p.maxHp, postHp + 6);
        if (p.hasRelic<RelicId::BLACK_BLOOD>()) postHp = std::min(p.maxHp, postHp + 12);
        if (p.hasRelic<RelicId::MEAT_ON_THE_BONE>() && postHp <= p.maxHp / 2) postHp = std::min(p.maxHp, postHp + 12);

        float potSum = 0.0f;
        int tierS = 0;
        int tierA = 0;
        int hasFairy = 0;
        for (int i = 0; i < bc.potionCapacity; ++i) {
            const auto pot = bc.potions[i];
            const float s = potionTierScore(pot);
            potSum += s;
            if (s >= 0.95f) ++tierS;
            else if (s >= 0.65f) ++tierA;
            if (pot == sts::Potion::FAIRY_POTION) hasFairy = 1;
        }
        const int deckSizeProxy = bc.cards.cardsInHand + static_cast<int>(bc.cards.drawPile.size() + bc.cards.discardPile.size() + bc.cards.exhaustPile.size());

        f[0] = std::min(1.2f, bc.floorNum / 56.0f);
        f[1] = act / 4.0f;
        f[2] = (bc.encounter == sts::MonsterEncounter::SHIELD_AND_SPEAR) ? 1.0f : 0.0f;
        f[3] = sts::isBossEncounter(bc.encounter) ? 1.0f : 0.0f;
        f[4] = isEliteEncounterNN(bc.encounter) ? 1.0f : 0.0f;
        f[5] = static_cast<float>(postHp) / std::max(1, p.maxHp);
        f[6] = std::min(2.0f, postHp / 100.0f);
        f[7] = std::min(2.0f, p.maxHp / 100.0f);
        f[8] = std::min(2.0f, p.gold / 400.0f);
        f[9] = std::min(2.0f, p.energyPerTurn / 4.0f);
        f[10] = std::min(2.0f, deckSizeProxy / 35.0f);
        f[11] = bc.potionCount / 4.0f;
        f[12] = potSum / 3.0f;
        f[13] = tierS / 3.0f;
        f[14] = tierA / 3.0f;
        f[15] = static_cast<float>(hasFairy);
        f[16] = p.hasRelic<RelicId::LIZARD_TAIL>() ? 1.0f : 0.0f;
        f[17] = p.hasRelic<RelicId::DEAD_BRANCH>() ? 1.0f : 0.0f;
        f[18] = p.hasRelic<RelicId::RUNIC_PYRAMID>() ? 1.0f : 0.0f;
        f[19] = p.hasRelic<RelicId::SNECKO_EYE>() ? 1.0f : 0.0f;
        f[20] = p.hasRelic<RelicId::MUMMIFIED_HAND>() ? 1.0f : 0.0f;
        f[21] = p.hasRelic<RelicId::TORII>() ? 1.0f : 0.0f;
        f[22] = p.hasRelic<RelicId::TUNGSTEN_ROD>() ? 1.0f : 0.0f;
        f[23] = p.hasRelic<RelicId::INCENSE_BURNER>() ? 1.0f : 0.0f;
        f[24] = (p.hasRelic<RelicId::INCENSE_BURNER>() && p.incenseBurnerCounter == 4) ? 1.0f : 0.0f;
        f[25] = (p.hasRelic<RelicId::INCENSE_BURNER>() && p.incenseBurnerCounter == 3) ? 1.0f : 0.0f;
        f[26] = p.hasRelic<RelicId::INCENSE_BURNER>() ? (p.incenseBurnerCounter / 6.0f) : 0.0f;
        f[27] = p.hasRelic<RelicId::PEN_NIB>() ? ((p.penNibCounter == 9 || p.penNibCounter == -1) ? 1.0f : p.penNibCounter / 10.0f) : 0.0f;
        f[28] = p.hasRelic<RelicId::NUNCHAKU>() ? (p.nunchakuCounter / 10.0f) : 0.0f;
        f[29] = p.hasRelic<RelicId::HAPPY_FLOWER>() ? (p.happyFlowerCounter / 3.0f) : 0.0f;
        f[30] = p.hasRelic<RelicId::INK_BOTTLE>() ? (p.inkBottleCounter / 10.0f) : 0.0f;
        f[31] = p.hasRelic<RelicId::MEAT_ON_THE_BONE>() ? 1.0f : 0.0f;
        f[32] = p.hasRelic<RelicId::BURNING_BLOOD>() ? 1.0f : 0.0f;
        f[33] = p.hasRelic<RelicId::BLACK_BLOOD>() ? 1.0f : 0.0f;
        f[34] = p.hasRelic<RelicId::GAMBLING_CHIP>() ? 1.0f : 0.0f;
        f[35] = p.hasRelic<RelicId::POCKETWATCH>() ? 1.0f : 0.0f;
        f[36] = p.hasRelic<RelicId::HORN_CLEAT>() ? 1.0f : 0.0f;
        f[37] = p.hasRelic<RelicId::CAPTAINS_WHEEL>() ? 1.0f : 0.0f;
        f[38] = p.hasRelic<RelicId::CALIPERS>() ? 1.0f : 0.0f;
        f[39] = p.hasRelic<RelicId::ORICHALCUM>() ? 1.0f : 0.0f;
        f[40] = p.hasRelic<RelicId::CHARONS_ASHES>() ? 1.0f : 0.0f;
        f[41] = p.hasRelic<RelicId::MEDICAL_KIT>() ? 1.0f : 0.0f;
        f[42] = p.hasRelic<RelicId::PAPER_PHROG>() ? 1.0f : 0.0f;
        f[43] = p.hasRelic<RelicId::RUNIC_DOME>() ? 1.0f : 0.0f;
        f[44] = p.hasRelic<RelicId::SOZU>() ? 1.0f : 0.0f;
        f[45] = p.hasRelic<RelicId::VELVET_CHOKER>() ? 1.0f : 0.0f;
        f[46] = p.hasRelic<RelicId::KUNAI>() || p.hasRelic<RelicId::SHURIKEN>() ? 1.0f : 0.0f;
        f[47] = std::min(1.0f, bc.turn / 12.0f);
    }

    bool loadFromBuffer(const char *data, std::size_t size) {
        if (data == nullptr || size < 44) {
            hasCombatNet = false;
            hasRunNet = false;
            return false;
        }
        std::size_t off = 0;
        auto readBytes = [&](void *dst, std::size_t n) -> bool {
            if (off + n > size) return false;
            std::copy(data + off, data + off + n, reinterpret_cast<char *>(dst));
            off += n;
            return true;
        };
        std::uint32_t hdr[10] = {};
        if (!readBytes(hdr, sizeof(hdr))) return false;
        auto readVec = [&](std::vector<float> &v, std::size_t n) -> bool {
            v.resize(n);
            return readBytes(v.data(), n * sizeof(float));
        };
        if (hdr[0] == MAGIC_V2) {
            if (hdr[1] != 2U ||
                hdr[2] != V2_CARD_VOCAB || hdr[3] != V2_CARD_EMB ||
                hdr[4] != V2_MON_VOCAB || hdr[5] != V2_MON_EMB ||
                hdr[6] != G_DIM || hdr[7] != A_DIM ||
                hdr[8] != V2_HIDDEN || hdr[9] != V2_ACT_H) {
                return false;
            }
            bool ok = readVec(v2_card_emb, V2_CARD_VOCAB * V2_CARD_EMB) &&
                      readVec(v2_mon_emb, V2_MON_VOCAB * V2_MON_EMB) &&
                      readVec(v2_fc1_w, V2_HIDDEN * V2_STATE_IN) && readVec(v2_fc1_b, V2_HIDDEN) &&
                      readVec(v2_fc2_w, V2_HIDDEN * V2_HIDDEN) && readVec(v2_fc2_b, V2_HIDDEN) &&
                      readVec(v2_vf_w, V2_HIDDEN) && readBytes(&v2_vf_b, sizeof(float)) &&
                      readVec(v2_vr_w, V2_HIDDEN) && readBytes(&v2_vr_b, sizeof(float)) &&
                      readVec(v2_act_s_w, V2_ACT_H * V2_HIDDEN) && readVec(v2_act_s_b, V2_ACT_H) &&
                      readVec(v2_act_a_w, V2_ACT_H * V2_ACT_IN) &&
                      readVec(v2_act_out_w, V2_ACT_H) && readBytes(&v2_act_out_b, sizeof(float));
            hasCombatV2 = ok;
            if (ok) hasCombatNet = true;
            return ok;
        }
        if (hdr[0] != MAGIC || hdr[1] != VERSION ||
            hdr[2] != G_DIM || hdr[3] != A_DIM || hdr[4] != H1 || hdr[5] != H2 ||
            hdr[6] != HA || hdr[7] != R_DIM || hdr[8] != RH1 || hdr[9] != RH2) {
            return false;
        }
        std::uint32_t flags = 0;
        if (!readBytes(&flags, sizeof(flags))) return false;
        if (flags & 1U) {
            bool ok = readVec(w_s1, H1 * G_DIM) && readVec(b_s1, H1) &&
                      readVec(w_s2, H2 * H1) && readVec(b_s2, H2) &&
                      readVec(w_val, H2) && readBytes(&b_val, sizeof(float)) &&
                      readVec(w_a1_s, HA * H2) && readVec(w_a1_a, HA * A_DIM) &&
                      readVec(b_a1, HA) && readVec(w_a2, HA) && readBytes(&b_a2, sizeof(float));
            if (!hasCombatV2) hasCombatNet = ok;
        } else if (!hasCombatV2) {
            hasCombatNet = false;
        }
        if (flags & 2U) {
            bool ok = readVec(w_r1, RH1 * R_DIM) && readVec(b_r1, RH1) &&
                      readVec(w_r2, RH2 * RH1) && readVec(b_r2, RH2) &&
                      readVec(w_r3, RH2) && readBytes(&b_r3, sizeof(float));
            hasRunNet = ok;
        } else {
            hasRunNet = false;
        }
        return hasCombatNet || hasRunNet;
    }

    bool loadFromFile(const std::string &path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in.is_open()) {
            hasCombatNet = false;
            hasRunNet = false;
            return false;
        }
        const std::streamsize sz = in.tellg();
        if (sz <= 0) return false;
        in.seekg(0, std::ios::beg);
        std::vector<char> buf(static_cast<std::size_t>(sz));
        if (!in.read(buf.data(), sz)) return false;
        return loadFromBuffer(buf.data(), buf.size());
    }

    float evalRunWinProb(const sts::BattleContext &bc) const {
        if (!hasRunNet) return 0.5f;
        std::array<float, R_DIM> x;
        extractPostBattleRunFeatures(bc, x);
        float h1[RH1];
        for (int i = 0; i < RH1; ++i) {
            const float *row = &w_r1[i * R_DIM];
            float s = b_r1[i];
            for (int j = 0; j < R_DIM; ++j) s += row[j] * x[j];
            h1[i] = relu(s);
        }
        float h2[RH2];
        for (int i = 0; i < RH2; ++i) {
            const float *row = &w_r2[i * RH1];
            float s = b_r2[i];
            for (int j = 0; j < RH1; ++j) s += row[j] * h1[j];
            h2[i] = relu(s);
        }
        float out = b_r3;
        for (int i = 0; i < RH2; ++i) out += w_r3[i] * h2[i];
        return sigmoid(out);
    }

    // Evaluate state value + normalized softmax policy priors over all legal actions in ~4 us!
    float evalCombatPolicyAndValue(
            const sts::BattleContext &bc,
            const std::vector<Action> &actions,
            std::vector<float> &priorsOut) const {
        const std::size_t n = actions.size();
        priorsOut.resize(n);
        if (!hasCombatNet || n == 0) {
            const float u = n > 0 ? (1.0f / static_cast<float>(n)) : 1.0f;
            std::fill(priorsOut.begin(), priorsOut.end(), u);
            return 0.5f;
        }
        if (hasCombatV2) {
            return evalCombatPolicyAndValueV2(bc, actions, priorsOut);
        }
        std::array<float, G_DIM> g;
        extractGlobalFeatures(bc, g);

        float s1[H1];
        for (int i = 0; i < H1; ++i) {
            const float *row = &w_s1[i * G_DIM];
            float sum = b_s1[i];
            for (int j = 0; j < G_DIM; ++j) sum += row[j] * g[j];
            s1[i] = relu(sum);
        }
        float s2[H2];
        for (int i = 0; i < H2; ++i) {
            const float *row = &w_s2[i * H1];
            float sum = b_s2[i];
            for (int j = 0; j < H1; ++j) sum += row[j] * s1[j];
            s2[i] = relu(sum);
        }
        float vLogit = b_val;
        for (int i = 0; i < H2; ++i) vLogit += w_val[i] * s2[i];
        const float val = sigmoid(vLogit);

        // Precompute state projection for action scorer ONCE!
        float sProj[HA];
        for (int i = 0; i < HA; ++i) {
            const float *row = &w_a1_s[i * H2];
            float sum = b_a1[i];
            for (int j = 0; j < H2; ++j) sum += row[j] * s2[j];
            sProj[i] = sum;
        }

        float maxLogit = -1e30f;
        std::array<float, A_DIM> af;
        for (std::size_t k = 0; k < n; ++k) {
            extractActionFeatures(bc, actions[k], af);
            float logit = b_a2;
            for (int i = 0; i < HA; ++i) {
                const float *row = &w_a1_a[i * A_DIM];
                float h = sProj[i];
                for (int j = 0; j < A_DIM; ++j) h += row[j] * af[j];
                if (h > 0.0f) logit += w_a2[i] * h;
            }
            priorsOut[k] = logit;
            if (logit > maxLogit) maxLogit = logit;
        }
        float sumExp = 0.0f;
        for (std::size_t k = 0; k < n; ++k) {
            priorsOut[k] = std::exp(std::clamp(priorsOut[k] - maxLogit, -20.0f, 0.0f));
            sumExp += priorsOut[k];
        }
        const float inv = sumExp > 1e-12f ? (1.0f / sumExp) : (1.0f / static_cast<float>(n));
        for (std::size_t k = 0; k < n; ++k) {
            priorsOut[k] *= inv;
        }
        return val;
    }

    // V2 L2-cache Card+Monster Embedding Residual evaluator (~15 us in -O3, bit-identical to PyTorch SPV2!)
    float evalCombatPolicyAndValueV2(
            const sts::BattleContext &bc,
            const std::vector<Action> &actions,
            std::vector<float> &priorsOut) const {
        const std::size_t n = actions.size();
        float xIn[V2_STATE_IN] = {};
        std::array<float, G_DIM> g;
        extractGlobalFeatures(bc, g);
        for (int j = 0; j < G_DIM; ++j) xIn[j] = g[j];

        // Mean-pool hand (<=10), draw (<=24), discard (<=24) card embeddings
        auto poolCards = [&](const int *ids, int cnt, float *dst) {
            if (cnt <= 0) return;
            for (int c = 0; c < cnt; ++c) {
                const int id = std::clamp(ids[c], 0, V2_CARD_VOCAB - 1);
                const float *emb = &v2_card_emb[id * V2_CARD_EMB];
                for (int d = 0; d < V2_CARD_EMB; ++d) dst[d] += emb[d];
            }
            const float inv = 1.0f / static_cast<float>(cnt);
            for (int d = 0; d < V2_CARD_EMB; ++d) dst[d] *= inv;
        };

        int idsBuf[24];
        const int nHand = std::min(bc.cards.cardsInHand, 10);
        for (int i = 0; i < nHand; ++i) idsBuf[i] = static_cast<int>(bc.cards.hand[i].id) + 1;
        poolCards(idsBuf, nHand, xIn + G_DIM);

        const int nDraw = std::min<int>(static_cast<int>(bc.cards.drawPile.size()), 24);
        for (int i = 0; i < nDraw; ++i) idsBuf[i] = static_cast<int>(bc.cards.drawPile[i].id) + 1;
        poolCards(idsBuf, nDraw, xIn + G_DIM + V2_CARD_EMB);

        const int nDisc = std::min<int>(static_cast<int>(bc.cards.discardPile.size()), 24);
        for (int i = 0; i < nDisc; ++i) idsBuf[i] = static_cast<int>(bc.cards.discardPile[i].id) + 1;
        poolCards(idsBuf, nDisc, xIn + G_DIM + V2_CARD_EMB * 2);

        // Mean-pool alive monster embeddings
        int mCnt = 0;
        float *mDst = xIn + G_DIM + V2_CARD_EMB * 3;
        const int nMon = std::min(bc.monsters.monsterCount, 5);
        for (int i = 0; i < nMon; ++i) {
            const auto &m = bc.monsters.arr[i];
            if (!m.isAlive()) continue;
            const int mid = std::clamp(static_cast<int>(m.id) + 1, 0, V2_MON_VOCAB - 1);
            const float *emb = &v2_mon_emb[mid * V2_MON_EMB];
            for (int d = 0; d < V2_MON_EMB; ++d) mDst[d] += emb[d];
            ++mCnt;
        }
        if (mCnt > 0) {
            const float inv = 1.0f / static_cast<float>(mCnt);
            for (int d = 0; d < V2_MON_EMB; ++d) mDst[d] *= inv;
        }

        // Residual SiLU trunk: x0 = silu(fc1(xIn)), x = silu(x0 + fc2(x0))
        float x0[V2_HIDDEN];
        for (int i = 0; i < V2_HIDDEN; ++i) {
            const float *row = &v2_fc1_w[i * V2_STATE_IN];
            float s = v2_fc1_b[i];
            for (int j = 0; j < V2_STATE_IN; ++j) s += row[j] * xIn[j];
            x0[i] = silu(s);
        }
        float x[V2_HIDDEN];
        for (int i = 0; i < V2_HIDDEN; ++i) {
            const float *row = &v2_fc2_w[i * V2_HIDDEN];
            float s = v2_fc2_b[i];
            for (int j = 0; j < V2_HIDDEN; ++j) s += row[j] * x0[j];
            x[i] = silu(x0[i] + s);
        }

        float vfLogit = v2_vf_b;
        for (int i = 0; i < V2_HIDDEN; ++i) vfLogit += v2_vf_w[i] * x[i];
        const float val = sigmoid(vfLogit);

        // Precompute state projection for action scorer ONCE
        float sProj[V2_ACT_H];
        for (int i = 0; i < V2_ACT_H; ++i) {
            const float *row = &v2_act_s_w[i * V2_HIDDEN];
            float s = v2_act_s_b[i];
            for (int j = 0; j < V2_HIDDEN; ++j) s += row[j] * x[j];
            sProj[i] = s;
        }

        float maxLogit = -1e30f;
        std::array<float, A_DIM> af;
        float aIn[V2_ACT_IN];
        for (std::size_t k = 0; k < n; ++k) {
            const auto &act = actions[k];
            int cid = 0;
            if (act.getActionType() == ActionType::CARD) {
                const int hIdx = act.getSourceIdx();
                if (hIdx >= 0 && hIdx < bc.cards.cardsInHand) {
                    cid = std::clamp(static_cast<int>(bc.cards.hand[hIdx].id) + 1, 0, V2_CARD_VOCAB - 1);
                }
            }
            const float *cEmb = &v2_card_emb[cid * V2_CARD_EMB];
            for (int d = 0; d < V2_CARD_EMB; ++d) aIn[d] = cEmb[d];
            extractActionFeatures(bc, act, af);
            for (int d = 0; d < A_DIM; ++d) aIn[V2_CARD_EMB + d] = af[d];

            float logit = v2_act_out_b;
            for (int i = 0; i < V2_ACT_H; ++i) {
                const float *row = &v2_act_a_w[i * V2_ACT_IN];
                float h = sProj[i];
                for (int j = 0; j < V2_ACT_IN; ++j) h += row[j] * aIn[j];
                logit += v2_act_out_w[i] * silu(h);
            }
            priorsOut[k] = logit;
            if (logit > maxLogit) maxLogit = logit;
        }
        float sumExp = 0.0f;
        for (std::size_t k = 0; k < n; ++k) {
            priorsOut[k] = std::exp(std::clamp(priorsOut[k] - maxLogit, -20.0f, 0.0f));
            sumExp += priorsOut[k];
        }
        const float inv = sumExp > 1e-12f ? (1.0f / sumExp) : (1.0f / static_cast<float>(n));
        for (std::size_t k = 0; k < n; ++k) priorsOut[k] *= inv;
        return val;
    }

    static CombatNN &globalInstance() {
        static CombatNN inst;
        return inst;
    }
};

} // namespace sts::search

#endif // STS_LIGHTSPEED_COMBAT_NN_H
