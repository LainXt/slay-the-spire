# 杀戮尖塔 1 · AI Agent

## 默认玩法 · 预训练铁甲战士打 A20

双击项目里的 `Apotheosis.cmd`，模型会自己启动游戏，从涅奥开始打一局随机种子的 A20 铁甲战士，目标是集齐三把钥匙并击败腐化之心。战斗出牌、用药、路线、事件和商店都由 Apotheosis 的整局策略控制。默认使用发布的 `pi3c10` 权重直接推理，Boss 战也采用这个策略。要接手，在游戏窗口按 **P**，再按一次交还给模型。

```powershell
.\Apotheosis.cmd                           # 模型从开局开始打
.\Apotheosis.cmd --advise                  # 自己打，模型在游戏里提示
.\Apotheosis.cmd --seed 4HIXW67JZKXZ2 --act1   # 固定种子，只打第一幕
```

Python 入口为 `python agent.py` 或 `python agent.py play [参数]`。启动器使用 Apotheosis 自己的虚拟环境与游戏存档，每局的操作、同步日志和结果保存在安装目录的 `runs/bridge/` 下。查看全部启动选项可运行 `.\Apotheosis.cmd --help`。

### 四职业统一启动入口

Apotheosis 上游目前仅发布了铁甲战士权重；猎手、机器人与观者通过 `--character` 自动路由到本地策略与混合战斗系统（默认 `--combat-backend hybrid`：**局内优先使用无求解器本地/神经战斗 AI，仅在 Boss、第四幕、高危精英、斩杀/高额来袭伤害或复杂大牌手牌回合才自动升级到原生求解器**；若求解器 Companion 未开启，则自动回退到纯本地 AI 完成战斗）。

双击 `PlayCharacter.cmd` 在菜单里选职业（1-4）或直接传入职业名；如果本地桥接（8766 端口）尚未运行，猎手 / 机器人 / 观者也会像铁甲战士一样**自动启动 Mod 版杀戮尖塔**并自动开局：

```powershell
.\PlayCharacter.cmd                                             # 交互式选择 1-4 职业（均支持自动启动游戏）
.\PlayCharacter.cmd silent                                      # 直接启动静默猎手（混合战斗，默认自动拉起 ModTheSpire）
.\.venv\Scripts\python.exe agent.py play --character ironclad   # 铁甲战士 → Apotheosis (pi3c10)
.\.venv\Scripts\python.exe agent.py play --character silent     # 静默猎手 → 混合战斗 + 四职业局外策略
.\.venv\Scripts\python.exe agent.py play --character defect     # 故障机器人 → 混合战斗 + 四职业局外策略
.\.venv\Scripts\python.exe agent.py play --character watcher    # 观者 → 混合战斗 + 四职业局外策略
.\.venv\Scripts\python.exe agent.py play --character silent --combat-backend local   # 纯无求解器本地战斗
.\.venv\Scripts\python.exe agent.py play --character ironclad --combat-backend hybrid # 用自研 RL + CombatNet 打铁甲战士
```

支持 `--seed`、`--ascension`、`--record`、`--combat-backend hybrid|local|engine`、`--combat-model` 与 `--no-launch`（禁用自动拉起 ModTheSpire）。首次使用猎手 / 机器人 / 观者前，确认已运行 `setup_windows.py` 使 CommunicationMod 的 `runAtGameStart=true`。

### 在另一台 Windows 电脑安装

本机已装在 `%LOCALAPPDATA%\Apotheosis`。迁移到新电脑时，先安装游戏、Git 和 uv，在 Steam 订阅 ModTheSpire、BaseMod 和原版 CommunicationMod，然后直接运行一键部署脚本（会自动拉取固定版本、同步虚拟环境并配置游戏）：

```powershell
.\SetupApotheosis.cmd
# 若游戏或工坊目录未被自动识别，可显式指定路径：
.\setup_apotheosis.ps1 -GameDir "D:\steam\steamapps\common\SlayTheSpire" -ModsDir "D:\steam\steamapps\workshop\content\646570"
```

自定义安装目录时，把环境变量 `APOTHEOSIS_HOME` 设为包含 `game.json` 和 `.venv` 的目录。模型来源及安装细节见 [Apotheosis 上游项目](https://github.com/StS-Apotheosis/Apotheosis)。

### 战绩与胜率统计（四职业汇总）

使用 `analyze_runs.py` 可汇总 Apotheosis 对局日志、本地 `training-data/` 轨迹以及 Steam `runs/` 历史，按职业输出胜率、A20 碎心率、平均到达层数、各幕通关率及最常见死因：

```powershell
.\.venv\Scripts\python.exe analyze_runs.py --ascension 20
.\.venv\Scripts\python.exe analyze_runs.py --include-steam --apotheosis --traces training-data --ascension 20
```

## 实验工具 · 自研策略、求解器与 MCP

以下章节用于开发和对照旧策略。其命令 `agent.py autoplay` 专门接管已经打开的实验对局，`evaluate.py` 评测的是这套策略。

在游戏中手动开始或继续一局后，MCP 客户端通过 `solve_combat` 把整场战斗交给计算器，可以随时读取手牌、能量和敌人意图。到奖励、地图、事件或商店时，桥接会提供当前画面支持的局外操作。

本项目复用一代的 [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod) 作为游戏侧接口。外部 AI 接管的用法参考了 [STS2-Agent](https://github.com/CharTyr/STS2-Agent)。本地自动接管从磁盘加载局外策略，无需 MCP 客户端、联网或 API Key。

```text
杀戮尖塔 1 + CommunicationMod ← stdin/stdout → game_bridge.py
                                                   ↕ 本地 HTTP
                                               agent.py ← MCP stdio → AI 客户端
```

## 实验桥接的 Windows 安装

1. 在 Steam 创意工坊订阅 [ModTheSpire](https://steamcommunity.com/sharedfiles/filedetails/?id=1605060445)、[BaseMod](https://steamcommunity.com/sharedfiles/filedetails/?id=1605833019)，再选用 [Communication Mod CJK](https://steamcommunity.com/sharedfiles/filedetails/?id=3748153752) 或 [原版 Communication Mod](https://steamcommunity.com/sharedfiles/filedetails/?id=2131373661)。中文游戏建议使用 CJK 版。在启动器中只勾选其中一个通信 Mod。
2. 安装 Python 3.11 或更新版本以及 [uv](https://docs.astral.sh/uv/)，在本目录打开 PowerShell 并执行下面的命令。使用原版 Communication Mod 时去掉 `--cjk`。安装脚本会在同目录备份已有的 `config.properties`，终端会打印备份路径。

   ```powershell
   uv sync
   .\.venv\Scripts\python.exe setup_windows.py --cjk --apply
   ```

3. 从 Steam 选择「游玩 Mod 版」，勾选 BaseMod 和所选的通信 Mod 后启动。进入游戏后开启游戏设置里的快速模式，手动开一局或继续已有对局。全新存档遇到战斗教程时，先在游戏里关掉教程提示。
4. 在项目目录执行以下命令。`health` 检查桥接是否已启动，`state` 检查能否读取游戏以及当前可执行的动作。

   ```powershell
   .\.venv\Scripts\python.exe agent.py health
   .\.venv\Scripts\python.exe agent.py state
   ```

工作区路径含空格或中文时，安装脚本会生成适合 CommunicationMod 的启动命令。移动项目或更换 Python 环境后，重新执行安装命令。若原版通信 Mod 返回乱码，可以用 `--encoding` 指定游戏 JVM 使用的编码。

## 接入 MCP 客户端

在支持 stdio 的客户端中添加本地 MCP 服务器。`command` 填项目虚拟环境内 `python.exe` 的绝对路径，`args` 依次填 `agent.py` 的绝对路径和 `mcp`。

```json
{
  "mcpServers": {
    "sts1-agent": {
      "command": "C:\\你的项目\\.venv\\Scripts\\python.exe",
      "args": ["C:\\你的项目\\agent.py", "mcp"]
    }
  }
}
```

也可以在客户端直接给出指令，例如「读取当前杀戮尖塔局面，帮我打完这场战斗，看到奖励就停」。支持 MCP prompts 的客户端可以选择 `play_current_run` 一路接管到游戏结束或遇到需要手动操作的画面。

| 工具 | 用途 |
| --- | --- |
| `get_state(full=false)` | 读取最新局面、`actions` 和当前决策依据 `decision`。需要完整牌组、地图或原始字段时设 `full=true`。 |
| `solve_combat(state_id)` | 把当前战斗交给原生计算器，等待战斗结算并返回局面。 |
| `act(state_id, action, index?, target?)` | 执行 `actions` 中的一项，并返回下一份稳定局面及其决策依据。`index` 和 `target` 从 0 开始，目标从动作的 `target_indices` 中选择。 |

游戏操作一次只提交一项。若提示局面变化或操作超时，重新读取局面后再决定下一步。接管期间请避免同时手动出牌。遇到上游暂时无法操作的画面，可以在游戏里手动处理，然后继续。

## 本地自动接管

手动开局后，在项目目录运行以下命令。`Ctrl+C` 暂停继续提交动作，已提交的动作仍由游戏结算。如果只想测试当前一场战斗，可以加 `--stop-on-reward`。

```powershell
.\.venv\Scripts\python.exe agent.py autoplay --max-actions 100
```

每个动作会标明来源 `learned`、`rules`、`forced`、`expert` 或 `engine`。遇到模型缺少样本且规则未覆盖的画面，程序会暂停。部分事件策略依赖语言对应的选项标签。

跳过卡牌奖励后，即使奖励列表仍显示这项卡牌，自动接管也会领取其他可领取奖励再继续。

### 局内战斗：无求解器优先 + 复杂局面自动升级求解器（`hybrid`）

`agent.py play`（非 Apotheosis 职业）、`agent.py autoplay` 与 `evaluate.py` 均默认采用 `--combat-backend hybrid`：
- **常规道中小怪战**：由 `combat_policy.py`（四职业无求解器战术策略）或已训练的神经战斗策略 `CombatNet`（`policies/rl_combat_ironclad.pt`，在铁甲战士对局中自动加载）直接通过 `game_bridge.py` 逐张出牌与用药，零搜索延迟。
- **复杂/高危局面自动升级求解器**：当 `should_escalate_to_solver` 检测到 Boss/第四幕、高危精英、致命/高额来袭伤害、8+ 手牌复杂连招、枯枝腐化或混乱眼复杂回合时，自动切换给游戏内 **STS1 Engine Solver + Companion（8767 端口）** 精确搜索；如果未安装或未启用 Companion，则无缝回退回本地战斗 AI 继续完成该场战斗。
- 可显式指定 `--combat-backend local`（全程纯无求解器）或 `--combat-backend engine`（全程交由原生计算器）。

训练自己的无求解器神经战斗模型 `CombatNet`（专家蒸馏 + 无求解器 PPO）：

```powershell
# 铁甲战士（C++ sts_lightspeed 蒸馏 + SL 最低掉血/省药水 PPO）：
.\.venv\Scripts\python.exe -m rl.train_combat --harvest-runs 200 --distill-epochs 14 --ppo-updates 40 --out policies/rl_combat_ironclad.pt

# 猎手 / 机器人 / 观者 · 局外离线神经模型（Phase 2：直接从清洗后的 A20H 人类轨迹训练 OutOfCombatNet）：
.\.venv\Scripts\python.exe -m rl.train_offline_ooc --data training-data/a20h-clean.jsonl.gz --character non_ironclad

# 猎手 / 机器人 / 观者 · 局内战斗模型蒸馏（Phase 3：从实机求解器轨迹蒸馏 4 职业 CombatNet）：
.\.venv\Scripts\python.exe -m rl.distill_live_combat --character THE_SILENT --traces training-data/eval-silent

# 固定 30 种子 A20 实机评测（Phase 4）：
.\.venv\Scripts\python.exe evaluate.py --seed-file seeds-silent-a20.txt --character THE_SILENT --ascension 20
.\.venv\Scripts\python.exe evaluate.py --seed-file seeds-defect-a20.txt --character DEFECT --ascension 20
.\.venv\Scripts\python.exe evaluate.py --seed-file seeds-watcher-a20.txt --character WATCHER --ascension 20
```

如需启用原生求解器作为 `hybrid` 升级后端或 `engine` 模式，请在同一次 ModTheSpire 启动中启用 **STS1 Engine Solver 1.0.25**、**STS1 Agent Engine Companion**、BaseMod 和所选的 Communication Mod（自动拉起模式会自动检测并加载 `mods/` 目录中的 solver JAR）。工具箱开场三选一由计算器自带的启发式选择，牌进入手牌后再开始战斗搜索。[对应计算器源码](https://github.com/zck070718/sts1-engine-solver/tree/8176964)

求解器使用游戏正在运行的敌人、牌堆、药水、意图和原生结算，在副本上比较路线。请让 solver 的全局「药水」为允许，想参与搜索的瓶位也需设置为允许。求解器使用引擎里的牌序及随机数状态，和人类 NoSL 可见的信息范围有差异。求解超时、无法验证路线或遇到未支持的画面时，自动接管会暂停并报告原因。

已有 `sts1-agent-combat-companion.jar` 时，将它和参考 solver JAR 放入游戏的 `mods` 目录，或在创意工坊订阅 [参考 solver](https://steamcommunity.com/sharedfiles/filedetails/?id=3839053516) 后只手动放入 companion。相同的 solver 只加载一份。若要从本项目源码重新构建 companion，用 JDK 9 或更新版本并执行：

```powershell
.\.venv\Scripts\python.exe build_engine_companion.py --game 'D:\Steam\steamapps\common\SlayTheSpire' --workshop 'D:\Steam\steamapps\workshop\content\646570' --solver 'C:\path\to\sts1-engine-solver.jar'
```

输出为 `build/sts1-agent-combat-companion.jar`。Companion 默认只监听本机 `127.0.0.1:8767`，与原有的桥接端口 `8766` 各自独立。求解接管默认每场最多 180 秒，可以用 `--combat-timeout` 调整。

## AI 接管的四类决策

每次读局面或执行操作后，`decision.area` 表示当前画面的决策板块。`decision.py` 提供局面摘要和 MCP 提示，`local_policy.py` 按板块加载并使用本地权重。修改训练权重后重新运行 `autoplay` 即可，修改桥接代码后需重启 Mod 版游戏。

| 场景 | AI 判断依据 |
| --- | --- |
| 路线 `route` | 比较每个可达入口后最多六个房间的相连路径，结合血量、药水、金币和牌组，考虑先打精英再到篝火与反过来的差异。 |
| 构筑 `deckbuilding` | 战后选牌会根据牌组短板比较伤害、防御、群攻、过牌和成长，扣除重复牌及缺前置条件的收益；有跳过选项时，只有边际价值为正的牌才会拿。 |
| 战斗 `combat` | 原生计算器搜索并执行整场战斗。进入战斗时已经打开的临时选牌也归这一类。 |
| 局外事件 `event` | 根据选项原文比较血量、诅咒和金币等代价。篝火、宝箱、战后奖励和 Boss 遗物各有对应的判断依据。进入商店查看商品后，购买与删牌转入构筑。 |

商店按可购买选项的名称、库存和实际价格比较买牌、药水、部分遗物与删牌。篝火升级、删牌和部分遗物选牌按网格中的卡牌 ID 选择。进入游戏结束画面时，CLI 输出游戏返回的 `victory` 字段。

目标是 A20 碎心。路线会追踪地图上的燃烧精英标记，强制领取绿、蓝钥匙，并在第三幕最后的篝火拿红钥匙。战后选牌和普通篝火决策另外使用 `heart.json` 中的线性启发式。这些权重用 [公开对局历史](https://github.com/MaT1g3R/Slay-the-Spire-data) 训练，按种子留出测试。模型只用楼层、可选牌、角色、阶段及当前血量等少量特征。重训命令如下。

```powershell
$history = Join-Path $env:TEMP 'Slay-the-Spire-data\runs'
.\.venv\Scripts\python.exe train_heart.py --history $history
```

如需接入更大规模的 `.run` / `.json.gz` / `.jsonl.gz` / `.tar.gz`（含 Mega Crit 官方遥测包 `{"event": ...}` 格式），可以直接用一键同步与重训脚本 `sync_heart_data.py`（自动拉取公开 `Slay-the-Spire-data`、合并放入 `training-data/sources/megacrit/` 或 `training-data/sources/priority/` 的数据，并同时拟合 `cards`、`camp` 与 `boss_relics`）：

```powershell
# 一键拉取公开 A20H 数据并重训 policies/heart-expanded.json（补齐 Boss 遗物权重）
.\.venv\Scripts\python.exe sync_heart_data.py

# 放入 Mega Crit 2020-07..11 切片后，严格清洗 + 主播 NoSL 3 倍加权训练
.\.venv\Scripts\python.exe sync_heart_data.py --dump D:\sts-dumps\2020 --strict-quality --min-timestamp 1593561600 --include-steam
```

也可以直接调用底层 `train_heart.py` 手动控制清洗导出与训练：

```powershell
# 1. 从大型原始归档中严格清洗出高质量 A20 碎心局（2020-07 起，去重、剔除指定种子与异常短局）
.\.venv\Scripts\python.exe train_heart.py --history D:\sts-dumps\2020 --strict-quality --min-timestamp 1593561600 --export-filtered training-data\a20h-clean.jsonl.gz

# 2. 用清洗后的大库打底 + 顶尖主播现版本 NoSL 样本 3 倍加权精调，输出包含 cards / camp / boss_relics 的新权重
.\.venv\Scripts\python.exe train_heart.py --history training-data\a20h-clean.jsonl.gz --priority-history .\training-data\streamer-nosl --priority-weight 3.0 --out policies\heart-expanded.json
```

当前可用归档含 132 局记录到腐化之心胜利的 A20 对局，四个角色均有覆盖。数据来源没有逐局标出 SL 规则，因此这些样本仅能视为 A20 碎心示范，不能声称为 A20 SL 连胜数据。种子级留出集上的选牌命中率约 68%，篝火选择约 89%。这衡量对人类示范的拟合，不能替代策略通关率。燃烧精英路线和三钥匙行为属于明确规则，目前没有足够可核验的公开逐局轨迹来训练它们。

## 分板块离线训练

### 同种子实机采样与复盘

在隔离游戏的 CommunicationMod 配置上运行 `setup_windows.py --cjk --apply --config <隔离配置文件> --port 18766 --training-character IRONCLAD --training-seed 4HIXW67JZKXZ2`，启动该实例后会在主菜单自动开始一局 A20。去掉种子参数可抽取新种子。下面的示例假设隔离实例的 companion 端口是 18767，每次重开用一个新的轨迹文件。

```powershell
.\.venv\Scripts\python.exe agent.py --port 18766 --record training-data/trial.jsonl autoplay --engine-port 18767 --heart policies/heart-expanded.json
.\.venv\Scripts\python.exe review_run.py training-data/trial.jsonl --heart policies/heart-expanded.json
```

轨迹保存局外决策前的局面、合法候选、实际动作及策略来源，并记录战斗交接前后血量、耗时和暂停原因。战后回血包含在血量差内。复盘脚本在已访问局面上重新打分。两个模型选了不同的动作后，后续结果要靠同种子重新实跑观察。

`policies/heart-expanded.json` 的拟合使用同一公开仓库的六个样本集。原先两个样本集作为 `train_heart.py --history` 输入，另外四个（`bad-silent`、`chegs`、`lose-all-gold-max-hp-sample`、`robit`）分别作为 `--extra-history` 输入。去重后有 292 局 A20 碎心示范，原有种子的分组固定，合计留出 58 个种子。新旧模型在相同样本上的比较在权重文件的 `evaluation` 字段中。

两次实跑只有一次抓牌分歧时，下面的命令可用后续同一场战斗入口的血量微调卡牌权重。脚本校验起点、牌组、候选、后续选择、敌人和检查点资源。每个种子只贡献一对样本。这个目标衡量短程血量，碎心率需独立种子整局验证。

```powershell
.\.venv\Scripts\python.exe fit_replays.py --parent policies/heart-expanded.json --pair training-data/live-a20-ironclad-01-replay.jsonl training-data/live-a20-ironclad-01-candidate.jsonl 3 6 --out training-data/heart-replay-pilot.json
```

### 批量固定种子评测

使用 `evaluate.py` 可以在同一批固定种子上连续开局、全自动打完并统计到达层数、各幕通关率、每幕战斗失血和 A20 碎心胜场。需要确保 Mod 版游戏已重启以加载支持 `/start` 的新版 `game_bridge.py`，并停在主菜单（建议用隔离实例避免覆盖正式存档）：

```powershell
.\.venv\Scripts\python.exe evaluate.py --seed-file seeds-ironclad-a20.txt --character IRONCLAD --ascension 20 --port 18766 --engine-port 18767
```

每局轨迹保存在输出目录下的 `<SEED>.jsonl`，逐局结果追加到 `summary.jsonl`，批次汇总写入 `aggregate.json`。如果某一局中途卡住（`stalled`）或报错，脚本会立刻停止批次并打印剩余种子——因为 CommunicationMod 无法从对局内直接放弃当前局，需手动在游戏里结束或放弃后再用剩余种子续跑。

### 路线 A：局外 RL 训练与部署（PPO + 战斗搜索）

`rl/` 目录实现了参考 AlphaDefect（实体 Embedding + 引擎预计算后果特征）与 `sts-rl-agent`（Candidate Scorer）的局外强化学习栈，负责抓牌、选路、商店、篝火、事件、Boss 遗物与选牌网，训练期和实机期共用同一份状态编码器：

1. **安装 PyTorch（CUDA）并编译 C++ `sts_lightspeed`**：
   ```powershell
   .\rl\setup_lightspeed.ps1
   ```
   （如只想先在内置高速宏观模拟器 `macro_sim` 上验证训练流程，只需执行 `uv sync --extra rl`。）
2. **BC 热启动 + PPO 训练**：
   ```powershell
   # 先用内置宏观模拟器快速联调（数分钟内跑完）：
   .\.venv\Scripts\python.exe -m rl.train_rl --env macro --bc-episodes 60 --ppo-updates 100 --out policies/rl_ironclad_macro.pt

   # 切换到 100% 还原的 C++ sts_lightspeed + 战斗搜索正式训练（自动启用 RTX 4060 CUDA）：
   .\.venv\Scripts\python.exe -m rl.train_rl --env lightspeed --mcts-sims 400 --bc-episodes 40 --ppo-updates 500 --out policies/rl_ironclad_a20.pt
   ```
3. **接入实机与固定种子评测**：
   ```powershell
   .\.venv\Scripts\python.exe agent.py autoplay --rl-model policies/rl_ironclad_a20.pt
   .\.venv\Scripts\python.exe evaluate.py --seed-file seeds-ironclad-a20.txt --rl-model policies/rl_ironclad_a20.pt --port 18766 --engine-port 18767
   ```
   A20 强制拿三钥匙与局外立即药水规则保留为硬护栏，其余局外决策由神经网络模型接管，战斗仍交给游戏内原生计算器。

初始权重位于 `policies/`。选牌使用 [公开主播对局记录](https://github.com/MaT1g3R/Slay-the-Spire-data)，路线、战斗和局外事件使用 [sts-bench 公开报告](https://github.com/alavico/sts-bench-results) 中可还原候选项的代理示范。初始代理示范的种子范围很小，泛化需另行检验。

复现初始训练时，从主播仓库取 `runs/200-rotating-sample` 和 `runs/panacea-ironclad-sample`，从评测仓库取 `campaign.html` 链接的 `play-*.html` 和 `2026-08-04/html` 下的对局报告。导入器按报告 ID 去重，并使用胜利或至少达到第 33 层的代理对局。

```powershell
.\.venv\Scripts\python.exe train_policy.py --area deckbuilding --history .\training-data\runs
.\.venv\Scripts\python.exe train_policy.py --area route --bench .\training-data\bench-reports
.\.venv\Scripts\python.exe train_policy.py --area combat --trace .\training-data\demonstrations.jsonl
.\.venv\Scripts\python.exe train_policy.py --area event --bench .\training-data\bench-reports
```

`--area all` 会生成有数据的板块。`--history` 可读取原版 `.run` 及 JSON、JSONL、ZIP 归档，当前只提取含候选项的奖励选牌。`--bench` 读取 sts-bench HTML 报告。`--trace` 读取本项目记录的「动作前局面 + 实际动作」。同一角色和种子的示范保留在同一评估分组。训练报告里的命中率衡量是否复现示范动作，通关率需另行实测。

收集示范时，在 MCP 服务器参数中追加全局选项，把原来的 `agent.py mcp` 改为 `agent.py --record 绝对路径\\demonstrations.jsonl mcp`。成功的 `act` 会记录示范。命令行的显式 `act` 也支持这个选项，直接用鼠标在游戏里点的动作目前不会被记录。

### 专家策略

专家素材的目录见 [A20 碎心专家素材](expert_training_sources.md)。`expert_data/` 中的 JSONL 数据保留每条比较的原始来源和适用条件。`advice` 是从作者打法讲解整理出的条件案例，`observed` 需要可回查的录像时间戳。专家权重只在当前职业、画面、条件和合法选项都吻合时参与排序，命中的操作打印 `expert`。其余场景沿用本地策略。

```powershell
$expert = @()
Get-ChildItem .\expert_data\*.jsonl | ForEach-Object { $expert += @('--expert', $_.FullName) }
.\.venv\Scripts\python.exe train_policy.py @expert
.\.venv\Scripts\python.exe agent.py autoplay --expert-mode nosl
```

`nosl` 只启用 NoSL 样本，也是自动接管的默认值。`sl` 只启用 SL 来源，方便对照训练，游戏中仍须由玩家手动读档。`all` 也包含规则未核实的来源，适合离线试验。`off` 用于对照初始策略。训练报告按文章来源留出评估，可覆盖的案例数量和对局通关率需要分别衡量。

## 本地接口与排查

- 默认地址为 `127.0.0.1:8766`。若端口被占用，安装脚本追加 `--port 其它端口`，并在 `agent.py` 的子命令前使用同一个 `--port`。
- HTTP 支持 `GET /health`、`GET /state`、`GET /state?full=1` 和 `POST /action`。操作请求需要请求头 `X-STS1-Agent: 1`，请求体字段与 MCP `act` 相同。接口仅监听本机，同一台机器上的程序可以连接。
- 如果桥接启动失败，查看游戏目录里的 `communication_mod_errors.log`。还原时先退出游戏，用安装脚本输出的备份替换对应的 `config.properties`。
- 首版通过本地 CLI 或 MCP 客户端操作。游戏内设置面板、内置模型配置和 F7/F8 控制属于后续功能。
