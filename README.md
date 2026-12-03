# AI3602 好友关系补全

**Recovering Friendship Links for Low-Degree Users with Three-Hop Paths**（基于三跳路径的低度用户好友关系补全）

课程归属为图数据挖掘中的链路预测，结合社交网络分析。项目问的是：用户只有很少的已知好友时，三跳路径能不能帮推荐系统找回他的真实好友？在什么条件下有用，又该怎样用？

**一句话结论**。直接用原始三跳路径数打破并列，只在 1 个好友的用户上有帮助，在高度用户上会被大节点拖累。本项目提出 **A-RA3**：对三跳路径按资源分配做度数归一化，再把它和二跳分数融合，融合权重随“预期的二跳证据量”（已知好友数 × 图的聚类系数）自动衰减。

- 在 3 张结构不同的真实网络、每张 10 次随机划分上，A-RA3 显著优于共同好友、热门度、原始三跳、Adamic-Adar、Resource Allocation 和 Local Path（54 个“数据集 × 组 × 对照方法”组合中 49 个在 Holm 校正后显著）。
- 与多跳随机游走 PPR 总体持平（1 好友组略低 0.5–1.6 个百分点，高度组持平或更好），计算量约为 PPR 的 1/11 到 1/20。PPR 在稠密图的高度用户上明显退化（NDCG@10 低 4.2 个百分点）。
- 对只剩 1 个好友的用户，A-RA3 相对热门度多出的命中有 67%–100% 来自与用户没有任何共同好友的候选人，也就是二跳完全看不到的“纯三跳补全”。

> 第一到第三阶段是初版（只有 Facebook、3 种排序规则、Recall@10），以下保留其说明。第四阶段是改进后的完整版，海报和汇报以第四阶段为准。

## 第一阶段：数据与划分

数据来自 Stanford SNAP 的合并 Facebook 好友边文件，压缩后约 214 KiB，包含 4,039 名匿名用户和 88,234 条无向好友关系。 [SNAP 数据说明](https://snap.stanford.edu/data/ego-Facebook.html)

固定随机种子，按好友边随机藏起约 20%，其余作为可见边，藏起的边作为答案。好友数按藏边后的图计算。用仍有至少一名好友、又有至少一条好友边被藏起的人来评估排名。种子 42 的划分最初用于试跑，在第四阶段改作**验证集**，所有超参数只在它上面选择。

| 藏边后每人的已知好友数 | 可评估人数（种子 42） | 第一轮试跑人数 |
| --- | ---: | ---: |
| 1 个 | 40 | 40 |
| 2–5 个 | 314 | 100 |
| 6 个及以上 | 3,302 | 100 |
| 合计 | 3,656 | 240 |

划分文件在 [data/baseline/facebook/seed_42](data/baseline/facebook/seed_42/)：`users.csv`（全部用户）、`visible_edges.csv`（算法唯一能看到的图）、`heldout_edges.csv`（答案，只在评估时读取）、`eligible_users.csv`（全部参评用户）、`pilot_users.csv`（240 名试跑对象）、`manifest.json`（来源、种子、文件 SHA-256）。

## 第二阶段：三种排序规则试跑

三种规则都先按共同好友数排序，同分时分别用固定随机顺序、候选人的可见好友数、三跳路径数来排。推荐名单生成后才读取答案边，计算每位用户的 Recall@10，并按可见好友数分组求平均。试跑结果在 [results/facebook/pilot/seed_42](results/facebook/pilot/seed_42/)，柱状图见 [figures/pilot_recall_at10.png](figures/pilot_recall_at10.png)。

第四阶段用新的向量化引擎重跑了试跑，`recommendations.csv` 现在包含全部 11 种方法的 Top 10 及其特征。原 3 种方法的数字与初版**完全一致**，因为沿用了同一个随机并列顺序。

## 第三阶段：Facebook 十次划分

种子 52–61 共 10 套划分，每套隐藏约 20% 的边并评估全部符合条件的用户。原 3 种规则的结果仍由 [figures/formal_recall_at10.png](figures/formal_recall_at10.png) 展示。新引擎逐用户复现了初版的 10,926 个命中数，结论没有变：

| 已知好友数 | 共同好友 | 同分看热门度 | 同分看原始三跳 |
| --- | ---: | ---: | ---: |
| 1 个 | 36.51% | 43.99% | 45.39% |
| 2–5 个 | 58.77% | 58.72% | 59.10% |
| 6 个及以上 | 47.92% | 47.28% | 47.40% |

初版的两个瓶颈直接推动了第四阶段。一是在 1 个好友组，原始三跳相对热门度的提升不显著（5 胜 3 平 2 负）。二是在 6+ 组，原始三跳稳定输给普通共同好友。

## 第四阶段：改进方法与全面评测

### 方法：A-RA3

记目标用户为 u、候选人为 v、可见图邻接矩阵为 A、度数为 k：

| 记号 | 定义 | 含义 |
| --- | --- | --- |
| RA2(u,v) | Σ_x a_ux a_xv / k_x | 二跳资源分配：经过热门中间人的路径权重低 |
| RA3(u,v) | Σ_{x,y} a_ux a_xy a_yv / (k_x k_y) | 三跳资源分配：两个中间人都按度数打折 |

**A-RA3：score(u, v) = RA2(u, v) + β / (1 + C · k_u) · RA3(u, v)**

- **度数归一化**解决大节点偏差。原始三跳数正比于路径条数，热门用户会靠“路过的路径多”排到前面。RA3 让每个中间人把资源平分给邻居，热门中间人的每条路径权重随之变小。
- **加权融合**代替硬性同分打破。三跳分数可以把“没有共同好友、但三跳联系很强”的候选人排进 Top 10，而不只是在共同好友数相同的人之间排序。
- **自适应权重**。C 是可见图的平均聚类系数，C · k_u 近似于一个真实好友与 u 预期拥有的共同好友数，即“预期二跳证据量”。好友少、或图本身聚类低（三角形少）时，三跳权重大；二跳证据充足时，权重自动衰减，回到高精度的 RA。
- RA2 与 RA3 的总资源都是 k_u，所以 β 无量纲。β = 3 由验证集选出，3 张图共用；C 从当前可见图实时计算，不需调参。可选的门控版本只对 k_u ≤ 5 的用户计算三跳，用来节省时间。

实现在 [src/methods.py](src/methods.py)，全部方法都基于稀疏矩阵按用户块批量计算。[单元测试](tests/test_run_baseline.py) 在随机小图上用暴力枚举逐项核对每个分数，PPR 与闭式解对照。

### 对照谱系

| 层次 | 方法 | 说明 |
| --- | --- | --- |
| 初版 | CN、CN + 热门度、CN + 原始三跳 | 第一到第三阶段的 3 种规则 |
| 经典二跳 | Adamic-Adar、Resource Allocation (RA) | 度数加权的强二跳基线 |
| 经典三跳 | Local Path (A² + εA³) | 直接对照“改进三跳 vs 经典三跳” |
| 多跳游走 | Personalized PageRank (PPR) | 检验“三跳 vs 更多跳”的边界 |
| 消融 | RA + RA3 同分打破 → 固定 λ 融合 → 只按度数自适应 (β/k_u) → A-RA3 | 逐步加入每个设计 |

不引入 GNN 或图嵌入：这里的目标是可解释、可逐项验证的局部方法，三张图都能在单机几分钟内跑完。

### 数据集

三张图都来自 SNAP，读入后去自环和重复边，节点 ID 按原 ID 顺序重编号为 0..n−1（Facebook 和 LastFM 本来就连续，不变）。

| 数据集 | 类型 | 节点 | 边 | 平均度 | 可见图聚类系数 C | 每次划分的 1 好友用户 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Facebook](https://snap.stanford.edu/data/ego-Facebook.html) | 社交（稠密） | 4,039 | 88,234 | 43.7 | 0.49 | 33–48 |
| [LastFM Asia](https://snap.stanford.edu/data/feather-lastfm-social.html) | 社交（稀疏、低聚类） | 7,624 | 27,806 | 7.3 | 0.23 | 455–499 |
| [ca-GrQc](https://snap.stanford.edu/data/ca-GrQc.html) | 合著网络（稀疏、高聚类） | 5,241 | 14,484 | 5.5 | 0.53 | 423–456 |

两张稀疏图让 1 好友组的样本量从几十人增加到每次划分四百多人，也提供了“稠密 / 稀疏低聚类 / 稀疏高聚类”三种结构对照。

### 实验协议

1. **验证集选参**（[src/run_validation.py](src/run_validation.py)）。只用种子 42 的划分，目标是 3 个度数组 NDCG@10 的简单平均。PPR 的重启概率和 Local Path 的 ε 按数据集各自选择，对基线更有利；A-RA3 的 β 和两个消融的权重用 3 张图共同的最优值。结果保存在 [selected_params.json](results/validation/selected_params.json)，网格在 [grid.csv](results/validation/grid.csv)。
2. **随机划分测试**（[src/run_formal.py](src/run_formal.py)）。每张图种子 52–61 共 10 次，藏 20% 的边，评估全部符合条件的用户，参数固定为验证集选出的值。
3. **受控冷启动**（[src/run_cold_start.py](src/run_cold_start.py)）。每张图选真实好友 ≥ 15 的用户（每个种子至多 400 人，种子 52–54），固定一个随机好友顺序。对 k = 1, 2, 3, 5, 10，只让前 k 个好友可见，其余作为答案，图的其他部分不变。同一批用户在不同 k 下对比，可见好友集合逐级嵌套。聚类系数 C 在去掉所有目标用户答案边的图上计算。
4. **指标**。Recall@10、NDCG@10、Hit@10、MRR@10 和 Recall@20。NDCG@10 的理想值按 min(答案数, 10) 计算，不受“答案多于 10 个”的天花板影响，所以主图使用 NDCG@10。
5. **统计检验**。随机划分以 10 次划分为配对单位，做配对 t 检验和 Wilcoxon 符号秩检验，在每个“数据集 × 组 × 指标”内对 10 个对照方法做 Holm 校正，同时报告 95% 置信区间和胜/平/负次数。冷启动先把每位用户在各种子上取平均，再以用户为单位做 Wilcoxon 检验和 bootstrap 置信区间，同样做 Holm 校正。
6. **防泄露**。排序只读 `visible_edges.csv`，答案边在全部名单生成后才读取，并检查可见边与答案边无交集。冷启动逐个用户删掉其答案边后重建图，并校验其可见好友恰为前 k 个。

### 结果一：随机划分主结果

![三张图三组用户的 NDCG@10](figures/main_ndcg_by_dataset.png)

NDCG@10，10 次划分的平均（加粗为该行最高）。完整的 11 种方法 × 5 个指标见 [summary.csv](results/formal/summary.csv)。

| 数据集 | 组 | CN | +热门 | +原始三跳 | AA | RA | LP | PPR | 固定λ | **A-RA3** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Facebook | 1 | 0.256 | 0.421 | 0.396 | 0.256 | 0.256 | 0.396 | **0.468** | 0.440 | 0.452 |
| Facebook | 2–5 | 0.467 | 0.498 | 0.497 | 0.513 | 0.515 | 0.497 | **0.572** | 0.571 | 0.572 |
| Facebook | 6+ | 0.569 | 0.564 | 0.565 | 0.588 | 0.605 | 0.565 | 0.565 | 0.597 | **0.607** |
| LastFM | 1 | 0.108 | 0.127 | 0.138 | 0.108 | 0.108 | 0.138 | **0.153** | 0.146 | 0.148 |
| LastFM | 2–5 | 0.194 | 0.203 | 0.216 | 0.223 | 0.220 | 0.216 | 0.245 | 0.244 | **0.247** |
| LastFM | 6+ | 0.297 | 0.296 | 0.302 | 0.317 | 0.299 | 0.302 | 0.321 | **0.327** | 0.323 |
| GrQc | 1 | 0.503 | 0.494 | 0.508 | 0.503 | 0.503 | 0.508 | 0.515 | 0.515 | **0.516** |
| GrQc | 2–5 | 0.605 | 0.592 | 0.592 | **0.653** | 0.651 | 0.592 | 0.651 | 0.651 | 0.649 |
| GrQc | 6+ | 0.661 | 0.650 | 0.649 | **0.724** | 0.723 | 0.649 | 0.719 | 0.720 | 0.723 |

A-RA3 减去对照方法的 NDCG@10 差值（百分点），括号内为 10 次划分的胜/平/负和 Holm 校正后的 p 值。全部组合见 [significance.csv](results/formal/significance.csv)。

| 数据集 | 组 | vs +热门 | vs +原始三跳 | vs RA | vs PPR |
| --- | --- | --- | --- | --- | --- |
| Facebook | 1 | +3.11（8/0/2，p=0.071） | +5.60（10/0/0，p<0.001） | +19.55（10/0/0，p=0.001） | −1.60（2/0/8，p=0.054） |
| Facebook | 6+ | +4.34（10/0/0，p<0.001） | +4.23（10/0/0，p<0.001） | +0.20（9/0/1，p<0.001） | +4.23（10/0/0，p<0.001） |
| LastFM | 1 | +2.07（10/0/0，p<0.001） | +0.93（10/0/0，p=0.001） | +4.02（10/0/0，p<0.001） | −0.54（1/0/9，p=0.016） |
| LastFM | 2–5 | +4.33（10/0/0，p<0.001） | +3.08（10/0/0，p<0.001） | +2.69（10/0/0，p<0.001） | +0.21（8/0/2，p=0.063） |
| GrQc | 1 | +2.21（10/0/0，p<0.001） | +0.84（9/0/1，p=0.002） | +1.34（9/0/1，p=0.005） | +0.14（7/0/3，p=0.48） |
| GrQc | 6+ | +7.26（10/0/0，p<0.001） | +7.41（10/0/0，p<0.001） | +0.02（6/0/4，p=0.67） | +0.34（10/0/0，p<0.001） |

- **对初版瓶颈的回应**。1 好友组相对热门度：LastFM +2.07、GrQc +2.21，10/10 胜且显著；Facebook +3.11，8 胜 2 负，但每次划分只有 33–48 人，校正后 p = 0.071。6+ 组不再负优化：初版原始三跳在 Facebook 6+ 输给 CN，A-RA3 比 CN 高 3.81 个百分点。
- **与 PPR 的边界**。9 个单元里，A-RA3 在 6 个不被任何方法显著超过。被显著超过的 3 个是：LastFM 1 好友组（PPR 高 0.54）、LastFM 6+ 组（固定 λ 消融版高 0.43）、GrQc 2–5 组（PPR 高 0.20，两个消融版高 0.2–0.3）。Facebook 1 好友组落后 PPR 1.6，但人数少，校正后 p = 0.054。对最冷的用户，更长的随机游走还有一点额外信息；但 PPR 在 Facebook 6+ 组低 4.2 个百分点，而且慢一个数量级。
- **与强二跳基线**。在高聚类的 GrQc 上，2–5 和 6+ 组 A-RA3 与 RA / AA 持平，自适应权重在这里自动退回 RA，符合设计预期。

### 结果二：受控冷启动

![同一批用户在 k 个已知好友下的 NDCG@10 和三跳增益](figures/cold_start_curve.png)

- **三跳增益随已知好友数单调衰减**。A-RA3 相对纯二跳 RA 的 NDCG@10 增益，Facebook 从 k=1 的 +25.4 降到 k=10 的 +1.9，LastFM 从 +18.2 降到 +4.9，GrQc 从 +6.3 降到 +0.7（各点 Holm 校正后均显著）。增益在 k≈5 后变小，低聚类的 LastFM 衰减最慢，这正是权重里用 C · k_u 的依据。
- 在 Facebook 和 GrQc 上，k ≥ 2 时没有任何基线显著超过 A-RA3（只有固定 λ 消融版在个别 k 上高 0.2–0.3）。Facebook 上 A-RA3 在 k = 2–10 都显著高于 PPR，k = 10 时高于 PPR 和原始三跳约 1.3。k = 1 时三者接近：GrQc 上 A-RA3 比原始三跳和 PPR 低约 0.5。
- **如实呈现的反例**。LastFM 冷启动中，原始三跳同分打破在 k ≤ 5 时最好（k=3 时比 A-RA3 高 2.8）。这里的目标用户是被“藏起大部分好友”的活跃用户，他们被藏起的真实好友平均度数约为 26，高于随机划分中真实好友的 17–20，经过热门中间人的路径本身就有信息，度数归一化反而丢掉了这部分信号。这说明 A-RA3 更适合“天然低度”的用户（结果一），对“活跃但好友列表大多未知”的用户，热门度信号值得保留。

### 结果三：三跳收益从哪里来，又为什么会失效

![1 好友组相对热门度多出的命中拆解](figures/cn0_decomposition.png)

**CN = 0 拆解**（[cn0_decomposition.csv](results/analysis/cn0_decomposition.csv)）。对 1 好友用户，A-RA3 比“CN + 热门度”多出的命中中，与用户没有任何可见共同好友（CN = 0）的候选人占：Facebook 67%（39 个多出命中中的 26 个）、LastFM 89%（212 个中的 189 个）、GrQc 超过 100%（CN = 0 的命中多出 318 个，CN > 0 的命中少了 11 个，合计多出 307 个）。这类候选人在二跳方法里根本进不了候选池，热门度排序也帮不上忙。这是三跳不可替代的核心场景。

![推荐对象与真实好友的度数比](figures/hub_degree_ratio.png)

**大节点偏差诊断**（[hub_degree.csv](results/analysis/hub_degree.csv)）。用 Top 10 推荐对象的平均可见度数除以被藏真实好友的平均度数，1 表示无偏。

- 热门度排序在稀疏图的低度组严重偏向大节点：LastFM 4.0×、GrQc 7.0×。
- 在 Facebook 6+ 组，原始三跳和 PPR 分别为 1.17× 和 1.19×，A-RA3 为 1.08×，这正是它们在该组落后约 4 个百分点的原因。
- 在 Facebook 1 好友组，纯二跳 RA 反而只推荐到真实好友度数的 0.20×，过度回避热门用户；三跳把这个比例拉回 0.33×。

### 结果四：消融与超参数

![消融阶梯与 β 敏感性](figures/ablation_sensitivity.png)

以初版“CN + 原始三跳”为起点，NDCG@10 的变化（百分点）：

- **度数归一化（RA3 同分打破）**贡献最大的一步：Facebook 2–5 / 6+ 组 +5.2 / +4.1，GrQc +6.1 / +7.4。
- **融合**主要帮助低度用户：Facebook 1 好友组再提高 1.8。固定 λ 在 Facebook 6+ 组又会退化 0.9，在 LastFM 6+ 组却有帮助。没有一个固定 λ 能同时照顾三种图，这就是需要自适应的原因。
- **只按度数自适应 (β/k_u)** 修复了 Facebook，但在低聚类的 LastFM 6+ 组比 A-RA3 低 1.28（10/10 负），在 GrQc 1 好友组低 2.16（10/10 负）。加入聚类系数后，一个 β 就能在三张图上同时接近最优。
- **β 敏感性**（验证集）。β 在 2–3 之间，三张图的宏平均 NDCG@10 差距都在 0.3 个百分点以内；β = 5 时 Facebook 和 LastFM 基本不变，GrQc 降 1.1；β = 10 时 GrQc 降 4.0。高聚类图更不需要三跳，β 宁小勿大。

### 结果五：效率

![时间与精度](figures/runtime_tradeoff.png)

单进程、512 个用户一块，测量打分加选出 Top 20 的时间（[runtime.csv](results/analysis/runtime.csv)，种子 52）。

| 每用户耗时 | CN | RA | 原始三跳 | A-RA3 | A-RA3（门控 k≤5） | PPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Facebook | 0.09 ms | 0.11 ms | 0.16 ms | 0.19 ms | 0.12 ms | 3.91 ms |
| LastFM | 0.22 ms | 0.24 ms | 0.30 ms | 0.29 ms | 0.25 ms | 4.43 ms |
| GrQc | 0.23 ms | 0.25 ms | 0.29 ms | 0.25 ms | 0.24 ms | 2.86 ms |

单用户复杂度：二跳为 O(Σ_{x∈N(u)} k_x)，三跳为 O(Σ_{x∈N(u)} Σ_{y∈N(x)} k_y)，PPR 为 O(T·|E|)（T = 40 次迭代）。A-RA3 比纯二跳 RA 多 0%–75% 的时间。门控版只给 k_u ≤ 5 的用户算三跳：在 Facebook 上省下 38% 的时间，NDCG@10 只降 0.2 个百分点；在 LastFM 上会降 1.2 个百分点，因为低聚类图的高度用户也需要三跳。

### 结论与适用范围

1. 三跳信息对低度用户有实际价值，而且大部分价值来自二跳完全看不到的 CN = 0 候选人。
2. 三跳必须做度数归一化；原始路径数会被大节点主导，并在高度用户上负优化。
3. 三跳该用多少，取决于预期的二跳证据量 C · k_u：好友越少、图越不聚类，越该依赖三跳。按这一点设计的 A-RA3 只需一个全局超参数。
4. 边界：对最冷的用户，PPR 这类更长的游走仍略好一点（约 0.5–1.6 个百分点）；对“活跃但好友列表大多未知”的用户，热门中间人的信号有价值，度数归一化会损失一些。所有结论都来自匿名静态图上的藏边模拟。

## 复现

在项目根目录运行。依赖 Python 3、NumPy、SciPy 和 Matplotlib（`pip install numpy scipy matplotlib`）。原始压缩包已在 `data/raw/`，缺失时脚本会从 SNAP 自动下载。

```powershell
python -B src/prepare_data.py --dataset facebook --seed 42     # 另两张图换成 lastfm / grqc
python -B src/prepare_data.py --dataset lastfm --seed 42
python -B src/prepare_data.py --dataset grqc --seed 42
python -B -m src.run_validation            # 只在种子 42 上选参，写 results/validation/
python -B -m src.run_formal --workers 6    # 3 张图 × 10 次划分，约 3 分钟
python -B -m src.run_cold_start --workers 9  # 受控冷启动，约 1 分钟
python -B -m src.analysis                  # CN=0 拆解、度数诊断、耗时
python -B -m src.plot_results              # 第四阶段全部图
python -B -m src.run_baseline              # 240 人试跑（第二阶段）
python -B -m src.plot_pilot ; python -B -m src.plot_formal ; python -B src/draw_pipeline.py
python -B -m unittest discover -s tests -v
```

29 项测试覆盖：边去重与划分、三张图的读取与编号、冷启动好友顺序；每个分数与暴力枚举一致、PPR 与闭式解一致、并列排序规则、指标公式；试跑推荐逐条复算；30 次划分覆盖全部参评用户且互不相同；所有汇总表和检验可由明细复算；测试参数等于验证集选出的参数。 [测试记录](results/stage_4_checks.txt)

## 文件

| 位置 | 内容 |
| --- | --- |
| [src/prepare_data.py](src/prepare_data.py) | 三张图的下载与读取、随机划分、冷启动好友顺序 |
| [src/methods.py](src/methods.py) | 11 种方法的打分、排序和指标 |
| [src/run_baseline.py](src/run_baseline.py) | 单次划分的排序与评估 |
| [src/run_validation.py](src/run_validation.py) · [src/run_formal.py](src/run_formal.py) · [src/run_cold_start.py](src/run_cold_start.py) | 选参、随机划分测试、受控冷启动 |
| [src/analysis.py](src/analysis.py) · [src/plot_results.py](src/plot_results.py) | 机理分析与耗时、第四阶段作图 |
| `data/baseline/<数据集>/seed_*` · `data/cold_start/<数据集>/seed_*` | 每次划分的可见边、答案边、参评用户和校验值 |
| `results/<数据集>/formal/seed_*` | 每次划分的逐用户指标（`.csv.gz`）、分组汇总和运行参数 |
| [results/formal/](results/formal/) | 跨数据集汇总：`by_split.csv`、`summary.csv`、`significance.csv`、`settings.json` |
| [results/cold_start/](results/cold_start/) · [results/analysis/](results/analysis/) · [results/validation/](results/validation/) | 冷启动汇总与检验、机理分析、选参记录 |
| [figures/](figures/) | 海报用图：`main_ndcg_by_dataset`、`cold_start_curve`、`cn0_decomposition`、`hub_degree_ratio`、`ablation_sensitivity`、`runtime_tradeoff`，以及初版的三张图 |

## 交接

- [Poster 交接](handoff/Poster交接.md) 汇总第四阶段的 Objective、A-RA3 方法说明、三数据集主结果、6 张海报用图、直观案例与口头讲解建议。
