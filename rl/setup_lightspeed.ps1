<#
.SYNOPSIS
    Install PyTorch RL extras (with CUDA if available) and build gamerpuppy/sts_lightspeed
    Python bindings (with Route A RL hooks) on Windows without requiring git or system CMake.
#>
param(
    [string]$ExternalDir = ".\external\sts_lightspeed",
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"

Write-Host "[1/5] Installing Python RL dependencies (torch, numpy)..." -ForegroundColor Cyan
uv sync --extra rl
$pyExe = (Resolve-Path .\.venv\Scripts\python.exe).Path

if (-not $CpuOnly) {
    $cudaOk = & $pyExe -c "import torch; print(int(torch.cuda.is_available()))"
    if ($cudaOk.Trim() -ne "1") {
        foreach ($cu in @("cu128", "cu126", "cu124")) {
            Write-Host "Trying CUDA PyTorch wheel ($cu)..." -ForegroundColor Yellow
            try {
                uv pip install --python $pyExe --reinstall torch --index-url "https://download.pytorch.org/whl/$cu"
                $cudaOk = & $pyExe -c "import torch; print(int(torch.cuda.is_available()))"
                if ($cudaOk.Trim() -eq "1") {
                    Write-Host "CUDA enabled via $cu." -ForegroundColor Green
                    break
                }
            } catch {
                Write-Host "Wheel $cu unavailable for this Python version; trying next..." -ForegroundColor DarkYellow
            }
        }
        if ($cudaOk.Trim() -ne "1") {
            Write-Host "Note: CUDA PyTorch wheel not available for this Python version (continuing with CPU torch)." -ForegroundColor Yellow
            Write-Host "Tip: For RTX 4060 CUDA, recreate .venv with Python 3.12: uv venv --python 3.12; uv sync --extra rl" -ForegroundColor Yellow
        }
    }
}

Write-Host "[2/5] Installing build helpers (cmake, ninja, pybind11) into .venv..." -ForegroundColor Cyan
uv pip install --python $pyExe cmake ninja pybind11

$cmakeExe = (Resolve-Path .\.venv\Scripts\cmake.exe).Path
$ninjaExe = (Resolve-Path .\.venv\Scripts\ninja.exe).Path
$pybindDir = (& $pyExe -m pybind11 --cmakedir).Trim()

function Install-GitHubZip {
    param([string]$Repo, [string]$DestDir, [string[]]$Branches = @("master", "main"))
    $zipPath = Join-Path $env:TEMP (($Repo -replace '/', '_') + ".zip")
    $downloaded = $false
    foreach ($branch in $Branches) {
        $url = "https://github.com/$Repo/archive/refs/heads/$branch.zip"
        try {
            Write-Host "Downloading $url ..."
            Invoke-WebRequest -Uri $url -OutFile $zipPath -UseBasicParsing
            $downloaded = $true
            break
        } catch {
            continue
        }
    }
    if (-not $downloaded) {
        throw "Could not download $Repo archive from GitHub."
    }
    $extractDir = Join-Path $env:TEMP (($Repo -replace '/', '_') + "_extract")
    if (Test-Path $extractDir) { Remove-Item -Recurse -Force $extractDir }
    Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force
    $inner = Get-ChildItem -Path $extractDir -Directory | Select-Object -First 1
    if (Test-Path $DestDir) { Remove-Item -Recurse -Force $DestDir }
    New-Item -ItemType Directory -Force -Path (Split-Path $DestDir) | Out-Null
    Move-Item -Path $inner.FullName -Destination $DestDir
    Remove-Item -Force $zipPath -ErrorAction SilentlyContinue
}

Write-Host "[3/5] Fetching gamerpuppy/sts_lightspeed + submodules (json, pybind11)..." -ForegroundColor Cyan
if (-not (Test-Path (Join-Path $ExternalDir "CMakeLists.txt"))) {
    $gitCmd = Get-Command git -ErrorAction SilentlyContinue
    if ($gitCmd) {
        New-Item -ItemType Directory -Force -Path (Split-Path $ExternalDir) | Out-Null
        git clone --recursive https://github.com/gamerpuppy/sts_lightspeed.git $ExternalDir
    } else {
        Install-GitHubZip -Repo "gamerpuppy/sts_lightspeed" -DestDir $ExternalDir
    }
}

$jsonDir = Join-Path $ExternalDir "json"
if (-not (Test-Path (Join-Path $jsonDir "CMakeLists.txt"))) {
    Write-Host "Populating nlohmann/json submodule..." -ForegroundColor Yellow
    Install-GitHubZip -Repo "nlohmann/json" -DestDir $jsonDir -Branches @("develop", "master")
}

$pybindSub = Join-Path $ExternalDir "pybind11"
if (-not (Test-Path (Join-Path $pybindSub "CMakeLists.txt"))) {
    Write-Host "Populating pybind11 submodule..." -ForegroundColor Yellow
    Install-GitHubZip -Repo "pybind/pybind11" -DestDir $pybindSub -Branches @("stable", "master")
}

# GCC 14+/16+ requires <algorithm> explicitly for std::sort / std::find / std::find_if.
$commonH = Join-Path $ExternalDir "include\sts_common.h"
$commonText = Get-Content -Path $commonH -Raw -Encoding UTF8
if ($commonText -notmatch "<algorithm>") {
    $commonText = $commonText -replace '#include <cstdint>', "#include <algorithm>`n#include <cstdint>"
    Set-Content -Path $commonH -Value $commonText -Encoding UTF8 -NoNewline
}

# Guard against null std::function callbacks / self-overwriting regainControlAction in sts_lightspeed.
$gcCpp = Join-Path $ExternalDir "src\game\GameContext.cpp"
$gcText = Get-Content -Path $gcCpp -Raw -Encoding UTF8
if ($gcText -match 'regain control lambda was null') {
    $gcText = $gcText -replace '(?s)void GameContext::regainControl\(\) \{.*?regainControlAction\(\*this\);\s*\}', "void GameContext::regainControl() {`n    if (!regainControlAction) {`n        screenState = ScreenState::MAP_SCREEN;`n        return;`n    }`n    auto fn = regainControlAction;`n    fn(*this);`n}"
    Set-Content -Path $gcCpp -Value $gcText -Encoding UTF8 -NoNewline
}
$bcCpp = Join-Path $ExternalDir "src\combat\BattleContext.cpp"
$bcText = Get-Content -Path $bcCpp -Raw -Encoding UTF8
if ($bcText -match 'auto a = std::move\(actionQueue\.popFront\(\)\);\r?\n\s*a\(\*this\);') {
    $bcText = $bcText -replace 'auto a = std::move\(actionQueue\.popFront\(\)\);\r?\n(\s*)a\(\*this\);', "auto a = std::move(actionQueue.popFront());`n`$1if (a) { a(*this); }"
    Set-Content -Path $bcCpp -Value $bcText -Encoding UTF8 -NoNewline
}

# Upgrade BattleScumSearcher2 (SP-MCTS Max-Backup, C=1.35, full hand dedup, tactical damage-aware playouts, SL HP+potion/LizardTail eval) & ScumSearchAgent2 (SL value comparison + elite/Shield&Spear/Heart multipliers).
$searcherH = Join-Path $ExternalDir "include\sim\search\BattleScumSearcher2.h"
$searcherHText = Get-Content -Path $searcherH -Raw -Encoding UTF8
if ($searcherHText -notmatch "maxEvaluation") {
    $searcherHText = $searcherHText -replace 'double evaluationSum = 0;', "double evaluationSum = 0;`n            double maxEvaluation = -1e18;"
    $searcherHText = $searcherHText -replace 'double explorationParameter = 3\*sqrt\(2\);', "double explorationParameter = 1.35;"
    Set-Content -Path $searcherH -Value $searcherHText -Encoding UTF8 -NoNewline
}

$agent2H = Join-Path $ExternalDir "include\sim\search\ScumSearchAgent2.h"
$agent2HText = Get-Content -Path $agent2H -Raw -Encoding UTF8
if ($agent2HText -match "stepsNoSolution = 5;") {
    $agent2HText = $agent2HText -replace 'int stepsNoSolution = 5;', 'int stepsNoSolution = 2;'
    $agent2HText = $agent2HText -replace 'int stepsWithSolution = 15;', 'int stepsWithSolution = 8;'
    Set-Content -Path $agent2H -Value $agent2HText -Encoding UTF8 -NoNewline
}

$agent2Cpp = Join-Path $ExternalDir "src\sim\search\ScumSearchAgent2.cpp"
$agent2Text = Get-Content -Path $agent2Cpp -Raw -Encoding UTF8
if ($agent2Text -notmatch "bestOutcomeValue") {
    $agent2Text = $agent2Text -replace '(?s)void search::ScumSearchAgent2::playoutBattle\(BattleContext &bc\) \{.*?\r?\n\}', @'
static bool isEliteOrAct4Encounter(sts::MonsterEncounter e) {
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

void search::ScumSearchAgent2::playoutBattle(BattleContext &bc) {
    std::vector<search::Action> bestActions;
    int bestOutcomePlayerHp = -1;
    double bestOutcomeValue = -1e18;
    int startPotions = bc.potionCount;
    int searchIter = 0;

    while (bc.outcome == Outcome::UNDECIDED && ++searchIter < 400) {
        if (bestActions.empty()) {
            bestOutcomePlayerHp = -1;
            bestOutcomeValue = -1e18;
        }
        if (bestOutcomePlayerHp >= bc.player.curHp && bc.potionCount >= startPotions &&
            bc.encounter != MonsterEncounter::THE_HEART && !bestActions.empty() &&
            static_cast<int>(bestActions.size()) <= stepsWithSolution) {
            stepThroughSolution(bc, bestActions);
            continue;
        }
        double mult = 1.0;
        if (bc.encounter == MonsterEncounter::THE_HEART) {
            mult = std::max(6.0, bossSimulationMultiplier * 1.5);
        } else if (isBossEncounter(bc.encounter) || bc.encounter == MonsterEncounter::SHIELD_AND_SPEAR) {
            mult = bossSimulationMultiplier;
        } else if (isEliteOrAct4Encounter(bc.encounter)) {
            mult = std::max(2.0, bossSimulationMultiplier * 0.5);
        }
        const std::int64_t simulationCount = static_cast<std::int64_t>(mult * simulationCountBase);

        search::BattleScumSearcher2 searcher(bc);
        searcher.search(simulationCount);

        if (searcher.outcomePlayerHp > 0 && !searcher.bestActionSequence.empty() &&
            (bestOutcomePlayerHp <= 0 || searcher.bestActionValue > bestOutcomeValue)) {
            bestActions = std::vector(
                    searcher.bestActionSequence.rbegin(),
                    searcher.bestActionSequence.rend());
            bestOutcomePlayerHp = searcher.outcomePlayerHp;
            bestOutcomeValue = searcher.bestActionValue;
        }

        simulationCountTotal += searcher.root.simulationCount;

        if (bestOutcomePlayerHp > 0 && !bestActions.empty()) {
            stepThroughSolution(bc, bestActions);
        } else {
            stepThroughSearchTree(bc, searcher);
        }
    }
}
'@
    $agent2Text = $agent2Text -replace '(?s)std::int64_t maxSimulations = -1;\r?\n\s*const sts::search::BattleScumSearcher2::Edge \*maxEdge = nullptr;.*?maxEdge = &edge;\r?\n\s*\}\r?\n\s*\}', "double bestEdgeVal = -1e18; std::int64_t bestSims = -1; const sts::search::BattleScumSearcher2::Edge *maxEdge = nullptr;`n        for (const auto &edge : curNode->edges) {`n            if (edge.node.simulationCount <= 0) continue;`n            const double val = edge.node.maxEvaluation;`n            if (val > bestEdgeVal || (val == bestEdgeVal && edge.node.simulationCount > bestSims)) {`n                bestEdgeVal = val; bestSims = edge.node.simulationCount; maxEdge = &edge;`n            }`n        }"
    Set-Content -Path $agent2Cpp -Value $agent2Text -Encoding UTF8 -NoNewline
}

$searcherCpp = Join-Path $ExternalDir "src\sim\search\BattleScumSearcher2.cpp"
$searcherText = Get-Content -Path $searcherCpp -Raw -Encoding UTF8
if ($searcherText -notmatch "estimateIncomingDamage") {
    Write-Host "Patching BattleScumSearcher2.cpp with SP-MCTS + tactical playouts + SL Boss/Heart search..." -ForegroundColor Yellow
    $searcherText = $searcherText -replace 'randGen\(bc\.seed\+bc\.floorNum\)', 'randGen(bc.seed + bc.floorNum * 131 + bc.turn * 17 + bc.player.cardsPlayedThisTurn)'
    $searcherText = $searcherText -replace 'node\.evaluationSum \+= evaluation;', "node.evaluationSum += evaluation;`n        if (evaluation > node.maxEvaluation) { node.maxEvaluation = evaluation; }"
    $searcherText = $searcherText -replace '(?s)double search::BattleScumSearcher2::evaluateEdge\(const search::BattleScumSearcher2::Node &parent, int edgeIdx\) \{.*?\r?\n\}', @'
double search::BattleScumSearcher2::evaluateEdge(const search::BattleScumSearcher2::Node &parent, int edgeIdx) {
    const auto &edge = parent.edges[edgeIdx];
    double qualityValue = 0;
    if (!bestActionSequence.empty() && edge.node.simulationCount > 0) {
        const double avgEvaluation = edge.node.evaluationSum / edge.node.simulationCount;
        const double blended = 0.55 * edge.node.maxEvaluation + 0.45 * avgEvaluation;
        const double evalRange = std::max(1e-6, bestActionValue - minActionValue);
        qualityValue = (blended - minActionValue) / evalRange;
    }
    double explorationValue = explorationParameter *
            std::sqrt(std::log(parent.simulationCount+1) / (edge.node.simulationCount+1));
    return qualityValue + explorationValue;
}
'@
    $searcherText = $searcherText -replace '(?s)int search::BattleScumSearcher2::selectFirstActionForLeafNode\(const search::BattleScumSearcher2::Node &leafNode\) \{.*?\r?\n\}', "int search::BattleScumSearcher2::selectFirstActionForLeafNode(const search::BattleScumSearcher2::Node &leafNode) {`n    return 0;`n}"
    $searcherText = $searcherText -replace '(?s)void search::BattleScumSearcher2::playoutRandom\(BattleContext &state, std::vector<Action> &actionStack\) \{.*?\r?\n\}', @'
static bool isDefenseOrMitigationCard(sts::CardId id) {
    switch (id) {
        case sts::CardId::DEFEND_RED: case sts::CardId::SHRUG_IT_OFF: case sts::CardId::IMPERVIOUS:
        case sts::CardId::FLAME_BARRIER: case sts::CardId::POWER_THROUGH: case sts::CardId::GHOSTLY_ARMOR:
        case sts::CardId::TRUE_GRIT: case sts::CardId::SECOND_WIND: case sts::CardId::IRON_WAVE:
        case sts::CardId::RAGE: case sts::CardId::ENTRENCH: case sts::CardId::DISARM:
        case sts::CardId::SHOCKWAVE: case sts::CardId::INTIMIDATE: case sts::CardId::PANIC_BUTTON:
        case sts::CardId::DARK_SHACKLES: case sts::CardId::APPARITION: case sts::CardId::GOOD_INSTINCTS:
        case sts::CardId::SENTINEL: case sts::CardId::BLIND: case sts::CardId::FEEL_NO_PAIN:
            return true;
        default: return false;
    }
}

static bool isPureBlockCard(sts::CardId id) {
    switch (id) {
        case sts::CardId::DEFEND_RED: case sts::CardId::GHOSTLY_ARMOR: case sts::CardId::IMPERVIOUS:
        case sts::CardId::PANIC_BUTTON: case sts::CardId::ENTRENCH: case sts::CardId::GOOD_INSTINCTS:
            return true;
        default: return false;
    }
}

static int estimateIncomingDamage(const sts::BattleContext &bc) {
    int total = 0;
    const bool intangible = bc.player.hasStatus<PlayerStatus::INTANGIBLE>();
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.isAlive() || !m.isAttacking()) { continue; }
        const auto info = m.getMoveBaseDamage(bc);
        if (info.damage <= 0) { continue; }
        const int perHit = intangible ? 1 : m.calculateDamageToPlayer(bc, info.damage);
        total += std::max(0, perHit) * std::max(1, info.attackCount);
    }
    return total;
}

void search::BattleScumSearcher2::playoutRandom(BattleContext &state, std::vector<Action> &actionStack) {
    Node tempNode;
    const bool isHeart = state.encounter == MonsterEncounter::THE_HEART;
    const bool isMajorFight = isHeart || isBossEncounter(state.encounter) || state.encounter == MonsterEncounter::SHIELD_AND_SPEAR;
    while (!isTerminalState(state)) {
        ++simulationIdx;
        enumerateActionsForNode(tempNode, state);
        if (tempNode.edges.empty()) { assert(false); }
        const int totalEdges = static_cast<int>(tempNode.edges.size());
        int selectedIdx = 0;
        if (totalEdges > 1 && state.inputState == InputState::PLAYER_NORMAL) {
            int cardCount = 0;
            while (cardCount < totalEdges && tempNode.edges[cardCount].action.getActionType() == ActionType::CARD) { ++cardCount; }
            int potionEnd = cardCount;
            while (potionEnd < totalEdges && tempNode.edges[potionEnd].action.getActionType() == ActionType::POTION) { ++potionEnd; }
            const int potionCount = potionEnd - cardCount;
            const int roll = std::uniform_int_distribution<int>(0, 99)(randGen);
            const bool lowHp = state.player.curHp * 2 < state.player.maxHp || state.player.curHp <= 25;
            const int potionChance = potionCount > 0 ? (isHeart ? 18 : (isMajorFight ? 7 : (lowHp ? 3 : 1))) : 0;
            if (potionChance > 0 && roll < potionChance) {
                selectedIdx = cardCount + std::uniform_int_distribution<int>(0, potionCount - 1)(randGen);
            } else if (cardCount > 0 && roll < 97) {
                const int incoming = estimateIncomingDamage(state);
                const int deficit = incoming - state.player.block;
                const bool keepBlock = state.player.hasStatus<PlayerStatus::BARRICADE>() || state.player.hasRelic<RelicId::CALIPERS>();
                if (deficit > 0 && roll < 62) {
                    int defIdxs[16]; int defCount = 0;
                    for (int i = 0; i < cardCount && defCount < 16; ++i) {
                        const auto &c = state.cards.hand[tempNode.edges[i].action.getSourceIdx()];
                        if (isDefenseOrMitigationCard(c.getId())) { defIdxs[defCount++] = i; }
                    }
                    if (defCount > 0) {
                        auto ddist = std::uniform_int_distribution<int>(0, defCount - 1);
                        selectedIdx = defIdxs[std::min(ddist(randGen), ddist(randGen))];
                    } else {
                        auto cdist = std::uniform_int_distribution<int>(0, cardCount - 1);
                        selectedIdx = std::min(cdist(randGen), cdist(randGen));
                    }
                } else if (deficit <= 0 && !keepBlock) {
                    int nonBlockIdxs[24]; int nbCount = 0;
                    for (int i = 0; i < cardCount && nbCount < 24; ++i) {
                        const auto &c = state.cards.hand[tempNode.edges[i].action.getSourceIdx()];
                        if (!isPureBlockCard(c.getId())) { nonBlockIdxs[nbCount++] = i; }
                    }
                    if (nbCount > 0) {
                        auto ndist = std::uniform_int_distribution<int>(0, nbCount - 1);
                        selectedIdx = nonBlockIdxs[std::min(ndist(randGen), ndist(randGen))];
                    } else {
                        selectedIdx = totalEdges - 1;
                    }
                } else {
                    auto cdist = std::uniform_int_distribution<int>(0, cardCount - 1);
                    selectedIdx = std::min(cdist(randGen), cdist(randGen));
                }
            } else {
                selectedIdx = totalEdges - 1;
            }
        } else if (totalEdges > 1) {
            selectedIdx = std::uniform_int_distribution<int>(0, totalEdges - 1)(randGen);
        }
        const auto action = tempNode.edges[selectedIdx].action;
        actionStack.push_back(action);
        action.execute(state);
        tempNode.edges.clear();
    }
}
'@
    $searcherText = $searcherText -replace '(?s)if \(handIdx > 0\) \{\r?\n\s*const auto &lastCard = bc\.cards\.hand\[handIdx-1\];.*?if \(isEqualToLastCard\) \{\r?\n\s*isUniqueAction = false;\r?\n\s*\}\r?\n\s*\}', "for (const auto &prevPair : playableHandIdxs) {`n            const auto &prevCard = bc.cards.hand[prevPair.first];`n            if (c.id == prevCard.id && c.getUpgradeCount() == prevCard.getUpgradeCount() && c.costForTurn == prevCard.costForTurn && c.cost == prevCard.cost && c.freeToPlayOnce == prevCard.freeToPlayOnce && c.specialData == prevCard.specialData) {`n                isUniqueAction = false; break;`n            }`n        }"
    $searcherText = $searcherText -replace '(?s)for \(auto pair : playableHandIdxs\) \{.*?node\.edges\.push_back\(\{Action\(ActionType::CARD, handIdx\)\}\);\r?\n\s*\}\r?\n\s*\}', "fixed_list<std::pair<int, int>, 5> targetOrder;`n    for (int tIdx = 0; tIdx < bc.monsters.monsterCount; ++tIdx) {`n        const auto &m = bc.monsters.arr[tIdx];`n        if (!m.isTargetable()) continue;`n        targetOrder.push_back({tIdx, (m.curHp + m.block) - (m.isAttacking() ? 25 : 0)});`n    }`n    std::sort(targetOrder.begin(), targetOrder.end(), [](auto a, auto b) { return a.second < b.second; });`n    for (auto pair : playableHandIdxs) {`n        const auto handIdx = pair.first;`n        const auto &c = bc.cards.hand[handIdx];`n        if (c.requiresTarget()) {`n            for (const auto &tp : targetOrder) { node.edges.push_back({Action(ActionType::CARD, handIdx, tp.first)}); }`n        } else {`n            node.edges.push_back({Action(ActionType::CARD, handIdx)});`n        }`n    }"
    $searcherText = $searcherText -replace 'if \(p == Potion::FAIRY_POTION\) \{\r?\n\s*node\.edges\.push_back\(\{Action\(ActionType::POTION, pIdx, -1\)\}\);\r?\n\s*continue;\r?\n\s*\}', "if (p == Potion::FAIRY_POTION) {`n            continue;`n        }"
    $searcherText = $searcherText -replace '(?s)double search::BattleScumSearcher2::evaluateEndState\(const BattleContext &bc\) \{.*?\r?\n\}', @'
static double potionPreserveValue(sts::Potion p, bool isHeart, bool isShieldSpear, bool isBoss, bool isElite) {
    if (isHeart || p == sts::Potion::EMPTY_POTION_SLOT || p == sts::Potion::INVALID) { return 0.0; }
    double hallwayVal = 12.0;
    switch (p) {
        case sts::Potion::FAIRY_POTION: case sts::Potion::GHOST_IN_A_JAR: case sts::Potion::CULTIST_POTION:
        case sts::Potion::DUPLICATION_POTION: case sts::Potion::GAMBLERS_BREW: case sts::Potion::SWIFT_POTION:
        case sts::Potion::LIQUID_MEMORIES: case sts::Potion::AMBROSIA: case sts::Potion::FOCUS_POTION:
        case sts::Potion::ENTROPIC_BREW: case sts::Potion::HEART_OF_IRON: case sts::Potion::FRUIT_JUICE:
            hallwayVal = 20.0; break;
        case sts::Potion::ANCIENT_POTION: case sts::Potion::BLESSING_OF_THE_FORGE: case sts::Potion::DEXTERITY_POTION:
        case sts::Potion::STRENGTH_POTION: case sts::Potion::REGEN_POTION: case sts::Potion::LIQUID_BRONZE:
        case sts::Potion::POTION_OF_CAPACITY: case sts::Potion::ENERGY_POTION: case sts::Potion::POWER_POTION:
        case sts::Potion::DISTILLED_CHAOS:
            hallwayVal = 15.0; break;
        default: hallwayVal = 12.0; break;
    }
    if (isShieldSpear) { return hallwayVal * 0.40; }
    if (isBoss) { return hallwayVal * 0.50; }
    if (isElite) { return hallwayVal * 0.70; }
    return hallwayVal;
}

static bool isEliteFight(sts::MonsterEncounter e) {
    switch (e) {
        case sts::MonsterEncounter::GREMLIN_NOB: case sts::MonsterEncounter::LAGAVULIN:
        case sts::MonsterEncounter::THREE_SENTRIES: case sts::MonsterEncounter::GREMLIN_LEADER:
        case sts::MonsterEncounter::SLAVERS: case sts::MonsterEncounter::BOOK_OF_STABBING:
        case sts::MonsterEncounter::GIANT_HEAD: case sts::MonsterEncounter::NEMESIS:
        case sts::MonsterEncounter::REPTOMANCER: case sts::MonsterEncounter::LAGAVULIN_EVENT:
        case sts::MonsterEncounter::COLOSSEUM_EVENT_NOBS:
            return true;
        default: return false;
    }
}

double search::BattleScumSearcher2::evaluateEndState(const BattleContext &bc) {
    const bool isHeart = bc.encounter == MonsterEncounter::THE_HEART;
    const bool isShieldSpear = bc.encounter == MonsterEncounter::SHIELD_AND_SPEAR;
    const bool isBoss = isBossEncounter(bc.encounter);
    const bool isElite = isEliteFight(bc.encounter);

    if (bc.outcome == Outcome::PLAYER_VICTORY) {
        double potionScore = 0.0;
        if (!isHeart) {
            for (int i = 0; i < bc.potionCapacity; ++i) {
                potionScore += potionPreserveValue(bc.potions[i], isHeart, isShieldSpear, isBoss, isElite);
            }
            const double hpScale = std::min(1.0, std::max(0.35, static_cast<double>(bc.player.curHp) / 24.0));
            potionScore *= hpScale;
        }
        const double lizardTailBonus = (!isHeart && bc.player.hasRelic<RelicId::LIZARD_TAIL>()) ? 28.0 : 0.0;
        const double lowHpPenalty = bc.player.curHp < 18 ? (18 - bc.player.curHp) * 0.85 : 0.0;
        const double metaBonus = (bc.player.maxHp * 1.35) + (bc.player.gold * 0.06);
        return 100.0 * (40.0 + bc.player.curHp - lowHpPenalty + potionScore + lizardTailBonus + metaBonus - (bc.turn * 0.01));
    } else {
        const bool couldHaveSpikers = bc.encounter == MonsterEncounter::THREE_SHAPES || bc.encounter == MonsterEncounter::FOUR_SHAPES;
        double energyPenalty = bc.energyWasted * -0.2 * (couldHaveSpikers ? 0 : 1);
        double drawBonus = bc.cardsDrawn * 0.03;
        double aliveScore = bc.monsters.monstersAlive * -4.0;
        return (1.0 - getNonMinionMonsterCurHpRatio(bc)) * 28.0 + aliveScore + energyPenalty + drawBonus + (bc.turn * 1.5);
    }
}
'@
    Set-Content -Path $searcherCpp -Value $searcherText -Encoding UTF8 -NoNewline
}

# Inject Route A RL C++ bindings into bindings/slaythespire.cpp (idempotent).
$bindingCpp = Join-Path $ExternalDir "bindings\slaythespire.cpp"
$rlHeader = (Resolve-Path .\rl\lightspeed_rl_bindings.hpp).Path -replace '\\', '/'
$cppText = Get-Content -Path $bindingCpp -Raw -Encoding UTF8
if ($cppText -notmatch "register_rl_bindings") {
    Write-Host "Patching bindings/slaythespire.cpp with Route A RL hooks..." -ForegroundColor Yellow
    $cppText = $cppText -replace '#include "slaythespire\.h"', "#include `"slaythespire.h`"`n#include `"$rlHeader`""
    $cppText = $cppText -replace '#ifdef VERSION_INFO', "    sts_rl::register_rl_bindings(m, agent, gameContext);`n`n#ifdef VERSION_INFO"
    Set-Content -Path $bindingCpp -Value $cppText -Encoding UTF8 -NoNewline
}

Write-Host "[4/5] Building slaythespire pybind11 module via CMake..." -ForegroundColor Cyan
$buildDir = Join-Path $ExternalDir "build"
if (Test-Path (Join-Path $buildDir "CMakeCache.txt")) {
    Remove-Item -Force (Join-Path $buildDir "CMakeCache.txt")
}
$hasCl = [bool](Get-Command cl -ErrorAction SilentlyContinue)
if (-not $hasCl -and (Test-Path "C:\msys64\ucrt64\bin\g++.exe")) {
    $env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
}

$cmakeArgs = @(
    "-S", $ExternalDir,
    "-B", $buildDir,
    "-DCMAKE_BUILD_TYPE=Release",
    "-DJSON_BuildTests=OFF",
    "-DPYTHON_EXECUTABLE=$pyExe",
    "-DPython3_EXECUTABLE=$pyExe",
    "-Dpybind11_DIR=$pybindDir"
)
if (-not $hasCl) {
    $cmakeArgs += @(
        "-G", "Ninja",
        "-DCMAKE_MAKE_PROGRAM=$ninjaExe",
        "-DCMAKE_SHARED_LINKER_FLAGS=-static-libgcc -static-libstdc++",
        "-DPYBIND11_STRIP=OFF"
    )
}

& $cmakeExe @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed (exit $LASTEXITCODE)." }

& $cmakeExe --build $buildDir --target slaythespire --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "CMake build failed (exit $LASTEXITCODE)." }

$pyd = Get-ChildItem -Path $buildDir -Recurse -Filter "*slaythespire*.pyd" | Select-Object -First 1
if (-not $pyd) {
    $pyd = Get-ChildItem -Path $buildDir -Recurse -Filter "*.pyd" | Select-Object -First 1
}
if (-not $pyd) {
    throw "Build succeeded, but no .pyd extension was found under $buildDir."
}
$sitePkg = (& $pyExe -c "import sysconfig; print(sysconfig.get_paths()['purelib'])").Trim()
Copy-Item -Force $pyd.FullName -Destination $sitePkg
Write-Host "Installed $($pyd.Name) -> $sitePkg" -ForegroundColor Green

Write-Host "[5/5] Verifying torch + slaythespire imports..." -ForegroundColor Cyan
& $pyExe -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
& $pyExe -c "import os; os.add_dll_directory(r'C:\msys64\ucrt64\bin') if os.path.isdir(r'C:\msys64\ucrt64\bin') else None; import slaythespire as sts; gc = sts.GameContext(sts.CharacterClass.IRONCLAD, 1, 20); snap = gc.rl_snapshot(); print('slaythespire OK | floor=', snap['floor'], '| actions=', len(snap['actions']), '| boss=', snap['boss'])"
