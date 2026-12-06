# 《杀戮尖塔 1》本地自动接管 Mod 交接

更新于 2026 年 12 月 6 日。项目根目录为 `C:\Users\iLna\OneDrive\文档\ChatGPT\slay the sprie`。Apotheosis 和它的对局日志单独存放在 `%LOCALAPPDATA%\Apotheosis`。自研实验的策略与代码位于项目内的 `policies/`、`expert_data/` 和 `engine_companion/`。

## 当前主线（2026 年 12 月 6 日）

项目默认使用 Apotheosis 的预训练铁甲战士策略 pi3c10，在独立的实机游戏实例里从涅奥打到终局，目标是 A20 碎心。项目根目录的 `Apotheosis.cmd` 和 `python agent.py play` 共用启动逻辑，直接运行 `python agent.py` 也会开始一局。默认关闭搜索，游戏窗口按 P 切换人机。安装位置、固定版本和短局验收命令见 README。

自研路线保留为独立实验。下文的 `autoplay`、MCP、训练和评测记录均指该路线。

## 自研路线的历史目标和进度

用户目标已明确为 A20 碎心，目标职业待指定。单人模式本地自动接管不需要 API Key 或逐步调用模型。战斗用游戏内的原生求解器，局外用 Python 策略。MCP 还可以读状态或显式提交单步动作。

此前实机测试使用 A0 铁甲战士，过程中有重试和人工继续，结束时仅确认取得绿钥匙。A20 三钥匙路线、进入第四幕及击败心脏仍待实机验证。

训练脚本从公开记录中筛出 132 局以腐化之心胜利结束的 A20 对局，并按种子留出测试，拟合战后选牌与篝火线性启发式。公开数据未说明逐局是否 SL，因此不能当作 A20 SL 连胜训练集或报告 SL 通关率。留出集选牌命中率 483/707，篝火命中率 134/151，代表拟合人类选择，不代表游戏胜率。

Companion 0.1.5 已复制到主游戏 `mods` 目录，已重启并验证实际加载。A20 时 Python 会优先选关键碎片，地图标记燃烧精英，第三幕末篝火取红钥匙。以上 A20 行为已有离线测试，尚未在 A20 实机验收。

## 2026-12-06 改动

1. **战斗中途停下自动续算与卡死保护**：`agent.py` 的 `solve_fight` 支持在求解器走完部分路线停下（如「路线已走完（不代表打不过）」）或单次超时（`CombatTimeout`）后自动重新交回求解器，最多连续交接 12 次；若连续两次交接前后战斗状态指纹完全不变则停止（防死循环）。
2. **战斗中选牌弹窗处理**：`game_bridge.py` 允许在 `COMBAT` 阶段遇到 `HAND_SELECT`、`GRID`、`CARD_REWARD` 时由 Python 读取合法选项并提交（禁用药水），由 `local_policy.combat_selection_action` 自动选择（例如赌博筹码/发现等），处理完再交回求解器。**因 `game_bridge.py` 由 CommunicationMod 启动，修改后必须重启 Mod 版游戏才会生效。**
3. **局外兜底与 Boss 遗物评分**：`local_policy.fallback_action` 为未被原有规则/模型覆盖的画面（未覆盖事件、`GRID`、`CARD_REWARD` 等）提供保底选择（`source="fallback"`），避免再因 `No supported local choice` 停机；`run_strategy.boss_relic_score` 为常见遗物及未列出遗物提供默认评分，不再返回 `None`。
4. **修复 A20 选牌绕过牌组评估与篝火保命规则**：`local_policy.py` 在可见牌组时不再直接用只看卡牌名和楼层的 `trained_choice` 覆盖选牌，而是改用结合牌组缺口的 `card_value` 并将 A20 线性模型转为小幅先验（`heart_prior`）；新增 `rest_rule`，A20 血量低于 40% 或 Boss 前篝火（第 15/32/49 层）血量低于 60% 时优先休息。
5. **虚拟环境说明**：当前 `.venv` 指向已不存在的 `C:\Users\iLna\vscode\.tools\python\python.exe`（注：仅沙盒内不可见），在宿主终端可直接用 `uv sync --extra rl` 安装含 PyTorch 的完整依赖（本次在无 torch 环境下临时使用 `C:\msys64\ucrt64\bin\python.exe` 运行 62 项单元测试，61 通过、1 项 PyTorch 测试自动跳过）。
6. **批量固定种子评测框架**：`game_bridge.py` 新增 `POST /start` 及主菜单 `can_start` 标记；`agent.py` 新增 `Client.start` 与 `autoplay(..., unattended=True)`（卡住时记录 `stalled` 并退出）；新增 `evaluate.py` 与 `seeds-ironclad-a20.txt`，可按种子表自动连续开局并输出 `summary.jsonl` 与 `aggregate.json`（单局卡住时停止批次并提示剩余种子）。
7. **参考 AlphaDefect 思路升级局外策略与训练特征**：
   - `run_strategy.py` 补全铁甲卡牌角色/依赖/联动（消耗体系、力量多段与收割、能量曲线、异蛇之眼/符文金字塔/枯木树枝/木乃伊之手/医疗箱等遗物联动）、根据当前幕 Boss（史莱姆老大/六火亡魂/守护者/收藏家/第一勇士等）及 A20 心脏需求动态抓牌；商店遗物表扩充至约 70 件、药水表扩充至约 30 种；Boss 遗物评分加入互斥/联动判断（如严禁异蛇+金字塔）；分级升级优先级表覆盖主要铁甲强升级并支持三瓶装遗物选牌。
   - `decision.py` 路线前瞻从 6 步扩至 8 步并在牌组摘要中附带费用；`agent.py` 在局内记录每场实际掉血 `combat_history` 传入决策上下文，`path_score` 与 `rest_rule` 结合本局近期实际战损及续航/地图遗物动态评估路线风险与休息阈值。
   - `local_policy.py` 扩展 Neow 祝福与高频关键事件（心灵绽放、幽灵议会、大鱼、古老文字、废液软泥、黄金神像、诅咒典籍、蜿蜒大厅及各类神殿），并支持篝火举重（Girya）、烟斗（Peace Pipe）、铲子（Shovel）与缩放仪（Pantograph）前算。
   - `heart_policy.py` 与 `train_heart.py` 升级为带牌组/遗物/Boss 上下文的线性特征（向后兼容旧版 `policies/heart*.json`），离线训练 `.run` 时按楼层重建当时牌组与遗物。
8. **路线 A 局外 RL 栈（`rl/`）**：新增 `rl/schema.py`、`rl/encoder.py`（实体 + 引擎后果特征编码器）、`rl/model.py`（PyTorch Entity-Attention Candidate Scorer + Value 网络）、`rl/ppo.py`（GAE + BC 热启动 + PPO）、`rl/train_rl.py`（统一训练脚本）、`rl/macro_sim.py`（高速铁甲 A20 宏观模拟器）、`rl/lightspeed_env.py` 与 `rl/setup_lightspeed.ps1`（C++ `gamerpuppy/sts_lightspeed` 编译与接入）以及 `rl/policy.py`。`local_policy.py`、`agent.py` 与 `evaluate.py` 已接入 `--rl-model`，可与现有 `sts1-engine-solver` 无缝联用。

## 运行和构建

Windows，Python 3.11+，项目由 `uv sync` 安装依赖。当前 `.venv` 已可用。本机 Steam 游戏目录为 `D:\steam\steamapps\common\SlayTheSpire`，工坊目录为 `D:\steam\steamapps\workshop\content\646570`。

1. 本机 Steam 默认列表使用 BaseMod、原版 CommunicationMod、STS1 Engine Solver **1.0.25** 和 Companion **0.1.5**。SpireSolverPublicMap 声明依赖原版 CommunicationMod，默认列表中只启用这一个通信 Mod。隔离测试实例使用 CJK 版和单独的配置目录。
2. 正式桥接配置为 `%LOCALAPPDATA%\ModTheSpire\CommunicationMod\config.properties`。本机游戏 JVM 的默认编码为 GBK。工作区移动后运行 `.\.venv\Scripts\python.exe setup_windows.py --apply --encoding gbk`。正式游戏的桥接监听 8766，计算器监听 8767。已独立验证正式配置的启动命令和中文传输，完整游戏重启待验证。
3. 从游戏里手动进一局，在项目 PowerShell 执行下面的命令。用 `Ctrl+C` 停止接管。`--stop-on-reward` 会在战后奖励列表停下，验收抓牌和跳过时应去掉它。

```powershell
.\.venv\Scripts\python.exe agent.py health
.\.venv\Scripts\python.exe agent.py state --full
Invoke-RestMethod http://127.0.0.1:8767/health
.\.venv\Scripts\python.exe agent.py autoplay --stop-on-reward
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Companion 用 `build_engine_companion.py` 构建。它编译到 Java 8，`--solver` 指向本地构建或取得的上游 JAR。上游对应提交 `8176964e4083ae96d7a4a5ea103525eb1a8557de`。本机曾使用 `%LOCALAPPDATA%\Temp\sts1-build-jdk\ecj-java8.jar`，该临时文件是 Eclipse Compiler 3.26。JDK 9+ 的 `javac` 也可以直接编译。重建并替换 JAR 后，游戏进程需重启才能加载新版本。[上游源码](https://github.com/zck070718/sts1-engine-solver/tree/8176964e4083ae96d7a4a5ea103525eb1a8557de)

```powershell
.\.venv\Scripts\python.exe build_engine_companion.py `
  --game 'D:\steam\steamapps\common\SlayTheSpire' `
  --workshop 'D:\steam\steamapps\workshop\content\646570' `
  --solver '.\build\sts1-engine-solver.jar'
```

## 入口和调用链

| 文件 | 接手要点 |
| --- | --- |
| `agent.py`、`game_bridge.py` | CLI/MCP 读取状态和提交单步动作。CommunicationMod 启动 Python 桥接，通过 stdin/stdout 通信。HTTP `127.0.0.1:8766`，动作校验 `state_id`、合法选项和目标。`agent.py` 的 `autoplay` 负责局内与局外切换。 |
| `engine_combat.py`、`engine_companion/src/CombatCompanion.java` | Python 通过 `127.0.0.1:8767` 的 `/start`、`/status`、`/stop` 委托本场战斗。每场一个会话令牌，按楼层申请，游戏线程调用 `Gameplay.startQuickSolve(true)`。轮询续约，失联或取消释放接管。正常局内结算结束才回到局外。 |
| `engine_companion/src/CommunicationGuard.java` | 跳过对求解副本的 CommunicationMod 回调，游戏线程上拦住被求解器占用时的写命令，允许实机 `state` 读取。另处理普通战后卡牌奖励的 `skip`，用原生奖励移除流程让该项退出列表。 |
| `decision.py`、`local_policy.py`、`run_strategy.py` | 生成决策上下文和合法动作候选。选路比较各入口后最多六个相连房间，估算火堆前后的血量、精英风险、药水和金币。选牌用当前牌组的角色缺口、重复牌及前置条件评分，历史选择率只做小幅调整；跳过同场比较。 |
| `train_policy.py`、`expert_policy.py` | 从跑局历史、代理报告、显式动作记录或带来源的专家条件案例构建权重。当前专家案例按 `nosl`、`sl`、`all`、`off` 筛选。 |

自动接管和 MCP 的 `solve_combat(state_id)` 都将整场战斗交给原生计算器。战斗期间桥接只读。工具箱的 ChooseOneColorless 界面由游戏线程调用计算器选择卡牌，然后继续求解。已在同一铁甲 A20 存档连续验证第 20、21 层。solver 用真实敌人、牌堆、药水和 RNG 搜索，药水继承面板的全局和逐瓶设置。Companion 的 `/health` 可查看全局用药设置。战斗样本保留供离线分析，运行时仅加载局外策略权重。

## 实机验收和排查

1. **接管冲突**。确认两个 `/health` 都通，在普通战斗启动 CLI 接管。接管期间 `state` 应能正常读取；对照测试环境中的额外出牌、用药、结束回合应由游戏端拒绝，solver 仍能完成战斗。随后验证可领奖及可继续下一房间。暂停、放弃和打开手动求解也要检查占用是否正确释放。当前 Java 测试直接调用补丁方法，尚未替代 ModTheSpire 下的端到端验证。
2. **跳过卡牌**。让一组低价值奖励走到 `skip`，确认不会加牌，原奖励项消失，金币或药水仍可领取。再测祈祷之轮等多个卡牌奖励的情况，确认只消费当前项。Python 自己也能在旧桥接行为下跳过重新露出的那一项。
3. **路线和抓牌质量**。用相同种子保存决策前局面、合法候选、实际选项和结果。先比较低血时火堆与精英的顺序、第一幕补伤害、成型后跳过弱牌，再看多个种子的失血、楼层和碎心率。当前房间伤害和卡牌边际价值为启发式估计，卡牌角色表只覆盖一部分原版牌；商店、升级、删牌和事件仍需继续补数据。

solver 主日志为 `%USERPROFILE%\sts1-engine-solver\solver.log`，轮转目录为同目录下的 `logs\`。旧归档 `solver-20261204-125727.log` 确有 `LIVE STATE CHANGED DURING SEARCH`，它证明求解期间实机状态变了，单凭这条日志无法确定指令来源。当前主日志能看到单场路线完整执行的记录；若要证明 0.1.1 的冲突和跳过已解决，还需把该记录与 CLI 及桥接的同一场动作对应起来。桥接启动或 Python 报错看游戏目录的 `communication_mod_errors.log`。排查时一并保留 CLI 输出、楼层、角色、难度和相关 Mods。

## 训练数据的实际覆盖

已用隔离实例重打铁甲 A20 种子 `4HIXW67JZKXZ2`。在相同起始搜索预算（10 秒、25,000 节点）下，旧模型和 292 局候选模型都从第 1 层打到第 6 层。第 3 层抓牌出现分歧，进第 6 层燃烧精英时分别为 58/75 和 75/75。两次固定预算采样都在燃烧精英暂停。随后观察到候选局第 6 层战斗完成，接回局外策略后已拿绿钥匙，在第 8 层战斗选牌界面暂停。该种子尚无整局结果。实测文件在 `training-data/live-a20-ironclad-01*.jsonl`，迁移时另带此忽略目录；复盘、拟合命令见 README。默认权重仍为 132 局版本，`--heart policies/heart-expanded.json` 可切换到扩大样本后的模型。

- `policies/deckbuilding.json` 使用玩家整局记录提取的 **5,853** 次选牌。路线 **359**、战斗 **356**、局外事件 **477** 条来自公开代理报告，后三项只覆盖两个种子。这些数据的动作命中率不能作为 A20 通关率。[玩家对局历史](https://github.com/MaT1g3R/Slay-the-Spire-data) · [代理报告](https://github.com/alavico/sts-bench-results)
- `expert_data/` 已整理 **14** 条攻略推导的条件案例，机器人 A20 SL 11 条，静默猎手规则未核实 3 条。权重在 `policies/expert.json`。默认 `nosl` 下没有这批可用样本。观者 72 连、猎手 200 连视频见 [专家素材索引](expert_training_sources.md)，当前没有训练用的逐动作录像样本。新增样本时保留时间戳和当时可见候选，把 SL 首次尝试与重试分开。
- 回放或新增示范可按 [README](README.md) 的 `--history`、`--bench`、`--trace` 和 `--expert` 入口导入。专家对照建议留整局、种子或来源作验证，并记录无法做出判断的样本比例。
