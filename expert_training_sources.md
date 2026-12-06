# 杀戮尖塔 1 · A20 碎心专家素材

这里记录可用于人工标注的玩家录像、复盘和攻略。分集数量和长度来自发布页目录。录像的完整性、每次读档的位置以及每条决策都需要看片核验。已经转成条件偏好的攻略样本存放在 `expert_data/`，由 `train_policy.py --expert` 生成单独的专家权重。

可直接训练的公开记录见 [MaT1g3R/Slay-the-Spire-data](https://github.com/MaT1g3R/Slay-the-Spire-data)。项目中经验证可还原出 132 局 A20 碎心胜利，包含战后选牌与篝火历史，种子可用于去重及整局留出。发布说明未标明逐局 SL 状态，所以训练归档将 SL 状态标记为未知。重建轻量选择策略可运行 `train_heart.py --history <仓库>/runs`。

## 优先收录

| 来源 | 规则和覆盖 | 标注入口 |
| --- | --- | --- |
| _Archerking · 观者 72 连 | 上传者标明进阶 20 碎心、不 SL。共 73 个编号分集，第 73 局碎心失败。约 41 小时。 | [整套录像](https://www.bilibili.com/video/BV1yu4y1x7DC/) · [第 72 局](https://www.bilibili.com/video/BV1yu4y1x7DC/?p=72) · [断连局](https://www.bilibili.com/video/BV1yu4y1x7DC/?p=73) |
| 星海天下 · 猎手 200 连 | 上传者明确允许 SL。合集有 98 段按胜场编号的录像，覆盖第 98～100、106～200 胜；另有两段战绩汇总。约 110 小时。 | [整套录像](https://www.bilibili.com/video/BV1yy421v7Cg/) · [第 98 胜，精简无限](https://www.bilibili.com/video/BV1yy421v7Cg/?p=3) · [第 99 胜，大卡组无限](https://www.bilibili.com/video/BV1yy421v7Cg/?p=4) · [第 200 胜](https://www.bilibili.com/video/BV1yy421v7Cg/?p=100) |
| Lifecoach · 观者 52 连 | 存档页标注 NoSL，目录有 43 个直播录像分集。部分分集包含多局，有的按胜场编号。适合补入另一位玩家的决策。 | [录像索引](https://www.bilibili.com/video/BV1VQ4y1s7y8/) · [编号 38](https://www.bilibili.com/video/BV1VQ4y1s7y8/?p=13) |
| NaveGreed · 轮换 30 连 | 社区战报记录四职业轮换 A20H 连胜。本人录像能定位第 29、30 局，整段录像及逐局连续性尚待对齐。 | [第 29 局](https://www.youtube.com/watch?v=Dhsz8Qhl5U8) · [第 30 局](https://www.youtube.com/watch?v=AMp9nSRFYF0) · [战报](https://www.reddit.com/r/slaythespire/comments/1plgc86/a20h_rotating_world_record_streak_update/) |
| 机器人 SL 316 连攻略 | 连胜为作者自述。文字包含过渡牌、精英战力和后期转型的判断条件。 | [作者攻略](https://www.bilibili.com/opus/1095240111052816390) |

铁甲战士可从 XecnaR 的公开录像找候选。社区记录提到战士 31 连，入库前还需要把每条录像与连胜场次、A20 碎心结果和 SL 规则对齐。[录像归档](https://www.youtube.com/channel/UCsM2sAW78zKMEbgB4D4Vuuw) · [社区记录](https://www.reddit.com/r/slaythespire/comments/1ufd1q5/world_records_in_sts/)

## 四个板块的标注内容

GitHub 的两个样本在提交 `097aaf3564c2247835162d267cbc7c55d2c9039e` 分别收录四职业轮换 200 局、铁甲战士 51 局。按各自归档文件的时间戳排序，最长的连续 A20 碎心胜局分别为 8 局、9 局。逐局原始链接、种子与训练／留出标记见 [17 局种子索引](expert_data/a20_heart_streak_seeds.json)。这两段都包含在本次 132 局示范里，公开记录未注明读档情况。

| 板块 | 每条示范保留的信息 |
| --- | --- |
| 路线 | 当时能走的节点、后续地图、血量和药水、实际走法。问号房内的结果只记在进入后的样本。 |
| 卡牌构筑 | 当前牌组、可买或可拿的候选、跳过选项、实际选择。升级、删牌和商店购买各有自己的候选。 |
| 战斗 | 操作前的手牌、能量、当前可见敌人意图和目标、药水及使用时机、实际动作和顺序。 |
| 局外事件 | 当时的选项文本、可选状态、当前资源、实际选择。开奖后的结果单独记录。 |

每条样本保留录像链接、分集、时间戳、角色、楼层和已知种子。玩家明确解释时再添加理由。若只看到后半场或看不清候选，就保留为复盘参考。NoSL 与 SL 分开记录，后者再区分首次操作、重试操作和重试前已知道的信息。评测按种子或整局切分，并尽量保留另一位玩家的整段示范。
