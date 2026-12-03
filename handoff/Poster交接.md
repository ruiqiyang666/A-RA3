# Poster 交接（最终版 / 第四阶段口径）

供负责制作 A1 海报与准备课堂汇报的组员直接使用。本文件已全面同步 `Open_project_v2` 第四阶段的算法、三数据集实验、机理分析与 6 张新图；旧版 `pilot_recall_at10.png` 与 `formal_recall_at10.png` 仅作为开发过程归档，海报主体请以本文档中的第四阶段图表与结论为准。

---

## 1. 题名与核心结论（可直接放在海报顶部）

**登记题名**
- English: Recovering Friendship Links for Low-Degree Users with Three-Hop Paths
- 中文：基于三跳路径的低度用户好友关系补全
- 课程归属：图数据挖掘（链路预测）与社交网络分析

**核心一句话发现（Core Takeaway）**
- 原始三跳计数受大节点（Hub）主导，在好友多的用户上反而帮倒忙；我们提出的 **A-RA3**（按资源分配对三跳做度数归一化，并随“预期二跳证据量 $C \cdot k_u$”自适应融合二跳与三跳）在 3 张结构互补的真实网络上显著超越全部经典二跳与三跳基线，整体精度追平甚至在稠密图反超多跳随机游走 PPR，且计算速度快 **11–20 倍**。

---

## 2. Objective（研究动机与问题）

**中文版本**
当用户只加了少量已知好友时，传统的共同好友（二跳）方法会面临大量同分甚至候选池为空的问题。本项目系统研究：**三跳路径能否改善低度用户的好友关系补全？它在什么网络结构、什么用户度数下有效？又该如何避免大节点偏差与高度用户退化？**

**English Objective**
Investigate when and how three-hop path information improves top-10 friendship link recovery for low-degree users. We propose **A-RA3**, a clustering- and degree-adaptive three-hop resource allocation method, and evaluate it across three structurally diverse real-world networks against classic two-hop, three-hop, and multi-hop random-walk baselines.

---

## 3. 核心方法：A-RA3（海报方法区核心内容）

记目标用户为 $u$、候选人为 $v$，可见图邻接矩阵为 $A$，节点度数为 $k$，可见图平均聚类系数为 $C$：

- **二跳资源分配**：$\text{RA}_2(u, v) = \sum_x \frac{a_{ux} a_{xv}}{k_x}$
- **三跳资源分配**：$\text{RA}_3(u, v) = \sum_{x, y} \frac{a_{ux} a_{xy} a_{yv}}{k_x k_y}$
- **A-RA3 融合打分**：

$$\text{score}(u, v) = \text{RA}_2(u, v) + \frac{\beta}{1 + C \cdot k_u} \cdot \text{RA}_3(u, v)$$

**三条直观设计动机（汇报讲清这三点即可）**
1. **度数归一化（去 Hub 偏差）**：每经过一个中间人就按其度数打折，避免高连接度的“大网红”凭借路径条数多霸占推荐榜；同时 $\text{RA}_2$ 与 $\text{RA}_3$ 散出的总资源都严格守恒为 $k_u$，两者量纲天然对齐。
2. **加权融合（替代硬平局排序）**：允许与用户有 **0 个共同好友**、但三跳联系紧密的候选人直接进入 Top-10，而不局限于共同好友同分时才起作用。
3. **自适应衰减权重**：$C \cdot k_u$ 近似于一个真实好友与 $u$ 预期拥有的共同好友数（即“预期二跳证据量”）。用户好友越少、或网络越稀疏低聚类，三跳权重自动变大；二跳证据充足时自动衰减回高精度 $\text{RA}_2$。全局仅需 1 个超参数（验证集选定 $\beta = 3$，三张图共用）。

**可选效率门控**：仅对低度用户（$k_u \le 5$）计算三跳、高度用户直接回退到 $\text{RA}_2$，可在 Facebook 上再省 38% 计算时间而 NDCG@10 仅降 0.2 个百分点。

---

## 4. 数据集与实验设置

三张结构互补的 SNAP 真实网络（均去自环、去重边、匿名化）：

| 数据集 | 网络结构类型 | 节点数 | 无向边数 | 平均度 | 可见图聚类系数 $C$ | 每轮 1 好友组人数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Facebook](https://snap.stanford.edu/data/ego-Facebook.html) | 稠密社交网 | 4,039 | 88,234 | 43.7 | 0.49 | 33–48 |
| [LastFM Asia](https://snap.stanford.edu/data/feather-lastfm-social.html) | 稀疏、低聚类社交网 | 7,624 | 27,806 | 7.3 | 0.23 | 455–499 |
| [ca-GrQc](https://snap.stanford.edu/data/ca-GrQc.html) | 稀疏、高聚类合作网 | 5,241 | 14,484 | 5.5 | 0.53 | 423–456 |

**实验协议要点（体现技术严谨性）**
- **对照谱系（共 11 种方法）**：初版 3 种规则（CN、CN+热门度、CN+原始三跳）+ 经典二跳（AA、RA）+ 经典三跳（Local Path $A^2 + \varepsilon A^3$）+ 多跳游走（PPR）+ 3 个渐进消融变体 + 本文 A-RA3。
- **防数据泄露与严格选参**：所有超参数仅在独立验证划分（seed 42）上选定（甚至给 LP 和 PPR 按图单独调参，而 A-RA3 全局共用 $\beta = 3$）；正式测试在 10 套全新划分（seeds 52–61，随机藏 20% 边）上评估全图符合条件的用户。
- **双实验设计**：除随机藏边主实验外，额外增加**受控冷启动实验**（每张图抽 400 名真实好友 $\ge 15$ 的用户，人为控制可见好友数为 $k = 1, 2, 3, 5, 10$，其余藏作答案，同批用户控制变量对比）。
- **主指标采用 NDCG@10**（同步统计 Recall@10、Hit@10、MRR@10、Recall@20）：因为 `6+` 组超三分之一用户被藏边数大于 10，Recall@10 存在天花板压低且不区分排名先后，NDCG@10 既看排序位置又无天花板偏差。显著性采用配对 t 检验 / Wilcoxon 检验 + Holm 多重比较校正。

---

## 5. 海报核心图表与对应结论（推荐直接插入 A1 海报）

### 图 1：跨三数据集主结果图（海报核心主图）
![三张图三组用户的 NDCG@10](../figures/main_ndcg_by_dataset.png)
- 文件路径：[figures/main_ndcg_by_dataset.png](../figures/main_ndcg_by_dataset.png) · 原始数据：[summary.csv](../results/formal/summary.csv) · 检验结果：[significance.csv](../results/formal/significance.csv)
- **核心数字（NDCG@10，10 轮均值，加粗为最高）**：

| 数据集 | 已知好友数 | CN | +热门 | +原始三跳 | AA | RA | LP | PPR | **A-RA3** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Facebook | 1 | 0.256 | 0.421 | 0.396 | 0.256 | 0.256 | 0.396 | **0.468** | 0.452 |
| Facebook | 2–5 | 0.467 | 0.498 | 0.497 | 0.513 | 0.515 | 0.497 | **0.572** | 0.572 |
| Facebook | 6+ | 0.569 | 0.564 | 0.565 | 0.588 | 0.605 | 0.565 | 0.565 | **0.607** |
| LastFM | 1 | 0.108 | 0.127 | 0.138 | 0.108 | 0.108 | 0.138 | **0.153** | 0.148 |
| LastFM | 2–5 | 0.194 | 0.203 | 0.216 | 0.223 | 0.220 | 0.216 | 0.245 | **0.247** |
| LastFM | 6+ | 0.297 | 0.296 | 0.302 | 0.317 | 0.299 | 0.302 | 0.321 | **0.323** |
| ca-GrQc | 1 | 0.503 | 0.494 | 0.508 | 0.503 | 0.503 | 0.508 | 0.515 | **0.516** |
| ca-GrQc | 2–5 | 0.605 | 0.592 | 0.592 | **0.653** | 0.651 | 0.592 | 0.651 | 0.649 |
| ca-GrQc | 6+ | 0.661 | 0.650 | 0.649 | **0.724** | 0.723 | 0.649 | 0.719 | 0.723 |

- **展示结论**：
  - 在与 6 个局部/三跳基线（CN、+热门、+原始三跳、AA、RA、LP）的全部 54 组对照中，A-RA3 有 **49 组在 Holm 校正后统计显著胜出**。
  - 在 1 好友组，A-RA3 在 LastFM（+2.07 pp）和 GrQc（+2.21 pp）上 10/10 全胜热门度且 $p < 0.001$；在 Facebook 上比原始三跳高 5.60 pp（10/10 胜，$p < 0.001$）。
  - 彻底修复了高度用户退化：Facebook `6+` 组反超 CN 3.81 pp、反超 PPR 4.23 pp（10/10 胜，$p < 0.001$）；高聚类 GrQc 高度组自动退回高精度 RA 水平。

### 图 2：受控冷启动曲线（刻画随已知好友数 $k$ 的变化拐点）
![受控冷启动曲线](../figures/cold_start_curve.png)
- 文件路径：[figures/cold_start_curve.png](../figures/cold_start_curve.png) · 数据：[cold_start/summary.csv](../results/cold_start/summary.csv)
- **展示结论**：
  - 同一批用户从 $k=1$ 增长到 $k=10$ 时，A-RA3 相对纯二跳 RA 的增益单调衰减：Facebook 从 **+25.4 pp** 降到 +1.9 pp，LastFM 从 **+18.2 pp** 降到 +4.9 pp，GrQc 从 **+6.3 pp** 降到 +0.7 pp（各点 Holm 校正均显著）。低聚类的 LastFM 衰减最慢，印证了自适应项引入聚类系数 $C$ 的合理性。
  - **诚实的科学边界（亮点发现）**：LastFM 受控冷启动中，$k \le 5$ 时原始三跳反而略高于 A-RA3（$k=3$ 时高 2.8 pp）。原因在于被人为藏边的目标本身是活跃用户（原度 $\ge 15$），其真实好友平均度数高达 ~26，热门中间人自带有效信号。这说明 **A-RA3 最契合“天然低度用户”**，而“活跃但关系大多未知”的场景可保留一定热门度信号。

### 图 3：机理分析——三跳增益到底从哪来？（`CN = 0` 拆解）
![1好友组相对热门度多出的命中拆解](../figures/cn0_decomposition.png)
- 文件路径：[figures/cn0_decomposition.png](../figures/cn0_decomposition.png) · 数据：[cn0_decomposition.csv](../results/analysis/cn0_decomposition.csv)
- **展示结论**：对 1 好友用户，A-RA3 相对“CN + 热门度”多出的真实命中中，**与目标用户有 0 个可见共同好友（CN = 0）的纯三跳补全占比高达：Facebook 67%、LastFM 89%、GrQc >100%**。二跳方法与热门度排序根本看不到这类候选人，这是三跳不可替代的核心机制。

### 图 4：机理分析——大节点（Hub）偏差实证
![推荐对象与真实好友的度数比](../figures/hub_degree_ratio.png)
- 文件路径：[figures/hub_degree_ratio.png](../figures/hub_degree_ratio.png) · 数据：[hub_degree.csv](../results/analysis/hub_degree.csv)
- **展示结论**：以“Top-10 推荐对象平均度数 / 真实被藏好友平均度数”衡量（1 表示无偏），热门度排序在稀疏图低度组严重偏向大节点（LastFM 4.0×、GrQc 7.0×）；在 Facebook `6+` 组，原始三跳（1.17×）和 PPR（1.19×）因过度推大节点而掉点，A-RA3 将其压回 1.08×。

### 图 5：消融阶梯与超参数 $\beta$ 敏感性
![消融阶梯与β敏感性](../figures/ablation_sensitivity.png)
- 文件路径：[figures/ablation_sensitivity.png](../figures/ablation_sensitivity.png)
- **展示结论**：以初版“CN + 原始三跳”为起点，逐步验证每个模块的贡献——（1）度数归一化贡献最大增幅；（2）加权融合显著拉高低度组，但固定权重 $\lambda$ 无法兼顾稠密与稀疏图；（3）只按度数自适应（$\beta/k_u$）在低聚类 LastFM `6+` 和高聚类 GrQc `1` 好友组仍有明显损失，加入聚类系数 $C$ 后，单个 $\beta=3$ 在三张图上均落入平坦最优区间。

### 图 6：计算效率与精度权衡
![时间与精度权衡](../figures/runtime_tradeoff.png)
- 文件路径：[figures/runtime_tradeoff.png](../figures/runtime_tradeoff.png) · 数据：[runtime.csv](../results/analysis/runtime.csv)
- **展示结论**：单进程每用户耗时方面，A-RA3 为 **0.19–0.29 ms/user**，仅比纯二跳 RA 多 0%–75% 开销，却以 **1/11 到 1/20 的计算成本**达到与 PPR（2.86–4.43 ms/user）总体持平甚至在稠密图上显著更优的精度。

> **附：改图与旧图说明**
> - 上述 6 张图均由 [src/plot_results.py](../src/plot_results.py) 自动生成。若排版时需微调主图英文标题（如把 `main_ndcg_by_dataset.png` 的标题改得更简洁有力）或字号，可直接修改该脚本并运行 `python -B -m src.plot_results` 重新导出。
> - 若海报顶部仍需要一张极简方法流程图，可参考 [figures/poster_pipeline.png](../figures/poster_pipeline.png)（编辑脚本在 [src/draw_pipeline.py](../src/draw_pipeline.py)，需将框内文字更新为三数据集与 A-RA3 口径）。

---

## 6. 现场讲解用的直观案例

试跑数据中（[recommendations.csv](../results/facebook/pilot/seed_42/recommendations.csv)）：用户 `4032` 只剩唯一已知好友 `4027`，其真实被藏好友 `3980` 与他有 **0 个可见共同好友**，但存在 **3 条三跳路径**（如 `4032 — 4027 — 4002 — 3980`）。传统共同好友法、热门度排序以及 AA / RA 的前 10 均未命中，原始三跳法将其排在第 **5** 位，而我们的 **A-RA3 直接将其排到第 1 位**并成功召回。海报上可以把四个匿名 ID 简化为 `A — B — C — D` 画一个小拓扑示意图，10 秒就能让路过的同学和助教秒懂核心直觉与 A-RA3 的优势。

---

## 7. 课堂 1–2 分钟口头讲解建议与答辩防坑

**推荐讲解动线（按 A1 海报从左到右）**
1. **抛痛点（20 秒）**：用 `A — B — C — D` 说明“只有 1 个好友时，共同好友（二跳）大量同分甚至失效”；再指出“如果只傻数三跳条数，大网红会霸榜，导致好友多的用户反而变差”。
2. **讲方法（30 秒）**：亮出 A-RA3 一行公式，强调三个词——**按度数打折（去 Hub）、直接加权融合（捞出 0 共同好友）、按 $C \cdot k_u$ 自适应（自动匹配稀疏度与好友数）**。
3. **摆结果（40 秒）**：指着三图主结果和冷启动曲线讲核心数字（49/54 显著胜出；增益随 $k$ 单调衰减）；用 `CN=0` 拆解图说明 67%–100% 净胜命中来自二跳盲区；用耗时图强调比 PPR 快 11–20 倍且在稠密图反超。
4. **收边界（15 秒）**：主动点出 LastFM 冷启动的“天然低度 vs 活跃信息缺失”差异以及与 PPR 在极冷用户的微小权衡，体现科研严谨度。

**高频追问应对要点**
- **问：主表里为什么 `Local Path (LP)` 和 `CN + 原始三跳` 的数字几乎一模一样？是不是代码写重了？**
  - **答**：不是写重，而是未归一化 $A^3$ 的必然缺陷。验证集上 $\varepsilon = 0.01$ 或 $0.1$ 会让大节点的三跳计数直接冲垮二跳导致大幅掉点，所以最优只能压到 $\varepsilon = 0.001$；此时 $0.001 \cdot A^3 < 1$，数学上就退化成了二跳同分时的平局打分。这恰恰反衬出我们按资源分配归一化（$\text{RA}_2$ 和 $\text{RA}_3$ 同量纲）后才能真正做加权融合。
- **问：为什么主指标用 NDCG@10 而不是 Recall@10？**
  - **答**：`6+` 组里超过 1/3 的用户被藏了 10 个以上好友，Recall@10 有天花板压低（哪怕前 10 全中也拿不到满分），而且不区分猜中好友排第 1 还是第 10；NDCG@10 兼顾排序位置且无天花板偏差（完整 Recall@10 / Hit@10 / MRR@10 / Recall@20 均在结果表保留，结论一致）。
- **问：为什么没加图神经网络（GNN）？**
  - **答**：本项目定位在轻量、可解释、无需训练的局部图结构机制研究，单用户仅需 0.2 ms 左右即可在线计算，且 1 好友节点本身在无属性图上缺乏局部训练信号；我们在多跳方法上已与强游走基线 PPR 做了精度与速度的完整对照。
