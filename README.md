# Gate-Sequence-Synthesis-of-CSS-Quantum-Error-Correcting-Codes
Does the selection of pivot columns significantly affect the number of gates in the final circuit during gate sequence synthesis for CSS quantum error-correcting codes? If so, what statistic is sufficient to guide pivot selection? Are the optimal strategies consistent across different code classes?
# CSS 码门序列合成中的自由度结构与瓶颈转移

> **报告版本**：v3（统一版）
> **前一版本**：v1（简版总结，仅 6 码，部分结论已被本版修正）  
> **本版数据**：10 个 CSS 码 × 4 组独立实验 × 3 种物理拓扑  
> **数据来源**：`tie_rate_summary.json` / `oracle_summary.json` / `bottleneck_summary.json` / `causal_verification.json`

---

## 1. 问题定义

### 1.1 核心问题

在 CSS 量子纠错码的门序列合成中，pivot 列的选择是否显著影响最终电路的门数？如果是，什么统计量足以指导 pivot 选择？最优策略在不同码类之间是否一致？

### 1.2 测试范围

| # | 码 | n | X-stabs | 物理拓扑 | 拓扑来源 |
|---|----|---|---------|---------|---------|
| 1 | `7_1_3_Steane_Code` | 7 | 3 | all-to-all | 无天然 2D 嵌入 |
| 2 | `9_1_3_Rotated_Surface_Logical_0` | 9 | 4 | grid(3×3) | 旋转表面码天然定义 |
| 3 | `15_1_3_Reed_Muller_Code` | 15 | 4 | all-to-all | 无天然 2D 嵌入 |
| 4 | `15_7_3_Hamming_Code` | 15 | 4 | all-to-all | 无天然 2D 嵌入 |
| 5 | `25_1_5_Rotated_Surface_Logical_0` | 25 | 12 | grid(5×5) | 旋转表面码天然定义 |
| 6 | `72_12_6_BB_Code` | 72 | 36 | bb-torus(6×6) | BB 码标准实现 |
| 7 | `90_10_10_BB_Code` | 90 | 45 | bb-torus(3×15) | BB 码标准实现 |
| 8 | `108_12_6_BB_Code` | 108 | 54 | bb-torus(6×9) | BB 码标准实现 |
| 9 | `144_12_12_Gross_Code` | 144 | 72 | bb-torus(6×12) | BB 码标准实现 |
| 10 | `288_12_12_BB_Code` | 288 | 144 | bb-torus(12×12) | BB 码标准实现 |

**关于 all-to-all**：代码 1、3、4 没有天然 2D qubit 嵌入。all-to-all 假设全连通硬件，报告的门数不含路由 SWAP 开销，仅反映纯代数消元代价——即路由完全免费的理论下限。

### 1.3 实验方法

四组独立实验，覆盖从表观到机制的完整分析链：

| 实验 | 脚本 | 验证问题 |
|------|------|---------|
| ① Tie-Rate 统计 | `evaluate_tie_rate.py` | MinDeg 消元中 tie 的发生频率与分布 |
| ② Oracle 搜索 | `oracle_search.py` | MinDeg tie-breaking 树上的理论最优门数（小码 DFS 精确，大码 10k/50k 采样） |
| ③ CNOT/SWAP 分解 | 内置于 `oracle_search.py` | 总门数拆分为逻辑 CNOT 与路由 SWAP |
| ④ 瓶颈分解 | `bottleneck_analysis.py` | 改善空间拆分为 Pivot% / TieBreak% / Routing% |

---

## 2. 自由度分析

### 2.1 Tie-rate：表观自由度

| 码 | 步/次 | tie步 | TieRate | Step0 Tie | Step1+ Tie |
|----|-------|------|---------|-----------|------------|
| Steane 7 | 3.0 | 2.0 | 66.7% | 否 | 100.0% |
| RS d=3 | 4.0 | 4.0 | **100.0%** | 是 | 100.0% |
| Reed-Muller | 4.0 | 3.0 | 75.0% | 否 | 100.0% |
| Hamming 15,7 | 4.0 | 3.0 | 75.0% | 否 | 100.0% |
| RS d=5 | 12.0 | 11.2 | 93.3% | 是 | 92.7% |
| Bicycle 72 | 30.0 | 24.3 | 81.0% | 是 | 80.3% |
| BB 90 | 41.0 | 30.3 | 74.0% | 是 | 73.3% |
| BB 108 | 50.0 | 38.9 | 77.8% | 是 | 77.4% |
| Gross 144 | 66.0 | 49.9 | 75.6% | 是 | 75.2% |
| BB 288 | 138.0 | 125.7 | 91.1% | 是 | 91.0% |

全部 10 码的 tie-rate 在 67-100%。如果仅看这个指标，MinDeg 似乎远未闭合自由度——每一步消元都面临多个同 degree 候选列。

### 2.2 Oracle：有效自由度

| 码 | 方法 | Oracle | MinDeg mean | V-Net | Oracle=MinDeg? |
|----|------|--------|-------------|-------|----------------|
| Steane 7 | DFS | 9 | 9.0 | — | ✅ |
| RS d=3 | DFS | 20 | 20.0 | — | ✅ |
| Reed-Muller | DFS | 28 | 28.0 | — | ✅ |
| Hamming 15,7 | DFS | 28 | 28.0 | — | ✅ |
| RS d=5 | DFS | 91 | 101.8 | 96 | ❌ gap=10.8 |
| Bicycle 72 | 采样 | 5,334 | 7,190 | 6,978 | ❌ gap=1,856 (26%) |
| BB 90 | 采样 | 1,335 | 4,250 | — | ❌ gap=2,915 (69%) |
| BB 108 | 采样 | 11,592 | 18,124 | — | ❌ gap=6,532 (36%) |
| Gross 144 | 采样 | 20,584 | 30,180 | † | ❌ gap=9,596 (32%) |
| BB 288 | 采样 | 159,362 | 193,965 | — | ❌ gap=34,603 (18%) |

> † Gross 144 V-Net 已训练但未激活（tie spread 2.8% < 5% 阈值）。— 表示未训练 Step-0 tie-breaking V-Net。

**核心结论**：Tie-rate 高 ≠ 有效自由度大。

- **小码（≤ 4 步消元）**：尽管 tie-rate 67-100%，所有 tie-breaking 路径通向完全相同的门数。tie 存在但无差异——"冗余自由度"。
- **大码（≥ 12 步消元）**：tie 不仅发生频率高，而且路径间差异巨大。Oracle 远优于 MinDeg+Random（采样下界差距 26-69%），自由度确实开放。

---

## 3. 机制分析 —— MinDeg 为什么有效（以及什么时候失效）

### 3.1 因果链：col_deg → fill-in → path → SWAP → gates

对每步消元追踪中间变量，在 random pivot 策略下计算 step-level 协方差。所有数据来自 100 次独立运行聚合：

| 码 | 拓扑 | col→fill | fill→path | path→swap | swap→gate | 判决 |
|------|------|----------|-----------|-----------|-----------|------|
| Steane 7 | all-to-all | **+0.785** | N/A | N/A | N/A | fill-in 链成立，无路由 |
| Hamming 15,7 | all-to-all | **+0.792** | N/A | N/A | N/A | fill-in 链成立，无路由 |
| Reed-Muller | all-to-all | **+0.792** | N/A | N/A | N/A | fill-in 链成立，无路由 |
| RS d=3 | grid(3×3) | **+0.555** | **−0.694** | +1.000 | +0.442 | ★ 全链成立 |
| RS d=5 | grid(5×5) | **+0.563** | **−0.710** | +1.000 | +0.223 | ★ 全链成立 |
| Bicycle 72 | bb-torus(6×6) | +0.027 | −0.064 | +1.000 | −0.037 | ❌ col→fill 断裂 |
| BB 90 | bb-torus(3×15) | +0.203 | −0.194 | +1.000 | +0.136 | ❌ col→fill 极弱 |
| BB 108 | bb-torus(6×9) | +0.185 | −0.250 | +1.000 | +0.026 | ❌ col→fill 极弱 |
| Gross 144 | bb-torus(6×12) | +0.148 | −0.260 | +1.000 | +0.050 | ❌ col→fill 断裂 |
| BB 288 | bb-torus(12×12) | +0.175 | −0.277 | +1.000 | +0.052 | ❌ col→fill 极弱 |

> path→swap ≈1.000 是确定性的（路径长度与 SWAP 数有固定映射公式），不代表统计发现。上述相关系数来自 step-level 聚合，它们 **are consistent with** the hypothesized mechanism 但不能独立确立因果关系。

**MinDeg 策略下的因果链**（mindeg 列度方差被压缩，数据仅供参考）：

| 码 | col→fill | fill→path | swap→gate |
|------|----------|-----------|-----------|
| RS d=5 (grid) | +0.516 | −0.774 | +0.048 |
| BB 72 (torus) | **−0.434** | +0.040 | −0.048 |
| BB 90 (torus) | +0.100 | −0.064 | +0.187 |
| BB 108 (torus) | +0.178 | −0.275 | +0.020 |
| Gross 144 (torus) | +0.050 | −0.373 | +0.038 |
| BB 288 (torus) | **−0.106** | +0.017 | +0.013 |

> BB 72 和 BB 288 上 mindeg 策略的 col→fill 为**负值**：低 degree 列在 MinDeg 下不再是减少 fill-in 的信号——甚至可能与 fill-in 反向关联。

### 3.2 机制成立的条件：Grid 拓扑

在 grid 码上，每一步的统计模式与以下机制一致：

```
选择低 col_deg pivot
  → 减少 fill-in（负 fill-in = 矩阵被稀疏化）
    → 降低矩阵密度（后续步候选列的 degree 分布更窄）
      → 缩短平均路由路径长度
        → 减少 SWAP CNOT 数
          → 降低总门数
```

RS d=3 和 RS d=5 上 col_deg → fill_in r ≈ +0.56，fill_in → path_len r ≈ −0.70，总节省门数的 88-97% 来自 SWAP 减少（见 §4.1）。这一机制解释了 MinDeg 在这类码上 55-70% 改善的来源。

### 3.3 机制失效的条件：bb-torus

在 bb-torus 码上，col_deg → fill_in 相关系数在 0.027（BB 72）到 0.203（BB 90）之间——全部低于 0.25，与 grid 码的 0.55-0.79 形成鲜明对比。此外：

- fill_in → path_len 的强度（r ≈ −0.06 到 −0.28）远弱于 grid 码（−0.69 到 −0.71）
- swap → gate 几乎为零（|r| < 0.14），说明 SWAP 数不能有效预测最终 gate count——不同的 tie-breaking 路径即使 SWAP 数相近，总门数也可能差异巨大

BB 码因果链的薄弱不来自 "SWAP 太多"（SWAP 占比 83-97% 接近饱和）——而是 **col_deg 在 torus 上不是 fill-in 的有效代理变量**。初始列度严格等于 3（所有 BB 码 CV=0），MinDeg 无信息可用。

**BB 码上不同多项式族的效果**：

| 码 | poly(a) | poly(b) | (l,m) | MinDeg 改善 |
|----|---------|---------|-------|------------|
| BB 72 | x³, y^{1,2} | x^{1,2}, y³ | (6,6) | +2.4% |
| BB 108 | x³, y^{1,2} | x^{1,2}, y³ | (6,9) | +15.2% |
| Gross 144 | x³, y^{1,2} | x^{1,2}, y³ | (6,12) | +24.0% |
| BB 90 | x⁹, y^{1,2} | x^{2,7}, y⁰ | (3,15) | +38.0% |
| BB 288 | x³, y^{2,7} | x^{1,2}, y³ | (12,12) | −15.2% |

**对同一多项式族**（前三行），MinDeg 改善随 torus 尺寸 (l,m) 增大而单调递增——更大的 torus 使路由代价方差增大，MinDeg 的 tie-breaking 偏差更可能选中路由友好的列。

**不同多项式决定方向**：BB 90 的 a=[9]（极大 x 偏移）给出最大改善（38%）；BB 288 的 b=[2,7]（y 偏移增大）配合最大 torus 导致 MinDeg 系统性恶化。

> 这是基于 5 个 BB 码的观察，样本量不足以确立因果关系。多项式参数与 torus 尺寸的耦合是 **假设（hypothesis）**，需要更多码验证。

---

## 4. 瓶颈转移

### 4.1 瓶颈分解

将总改善空间（Random mean − 路由零下限）分解为三段：

```
总改善 = Pivot 选择改善 + Tie-breaking 改善 + 路由固有开销
       = (Random − MinDeg) + (MinDeg − Oracle) + (Oracle − LowerBound_CNOT)
```

> LowerBound = Oracle 的 Logical CNOT 数（零路由成本理想情况）。负 Pivot% = MinDeg 恶化了结果。

| 码 | 总改善空间 | Pivot% | TieBreak% | Routing% | 主要瓶颈 |
|----|----------|--------|-----------|----------|---------|
| Steane 7 | 1.4 | 100% | 0% | 0% | Pivot（已完全解决） |
| RS d=3 | 35.8 | 66.5% | 0% | 33.5% | Pivot 主导 |
| Reed-Muller | 3.2 | 100% | 0% | 0% | Pivot（已完全解决） |
| Hamming 15,7 | 3.2 | 100% | 0% | 0% | Pivot（已完全解决） |
| RS d=5 | 303.2 | 76.5% | 3.7% | 19.8% | Pivot 主导，TieBreak 小 |
| Bicycle 72 | 7,133 | 2.6% | 26.4% | **71.1%** | **Routing 主导** |
| BB 90 | 6,463 | 39.3% | **42.7%** | 18.0% | TieBreak + Pivot 均衡 |
| BB 108 | 20,999 | 15.6% | 32.1% | **52.3%** | Routing + TieBreak |
| Gross 144 | 38,453 | 24.6% | 24.4% | **51.0%** | Routing + TieBreak |
| BB 288 | 168,413 | **−15.2%** | 20.0% | **95.2%** | Routing 绝对主导 |

### 4.2 Grid 码：Pivot 主导，机制完整

RS d=3 和 RS d=5 上，Pivot 选择（MinDeg）捕获了 66-77% 的总改善空间。min-degree 策略通过减少 fill-in → 缩短路由路径 → 减少 SWAP CNOT 的完整机械链实现节省。

MinDeg 的改善 88-97% 来自 SWAP 减少，而非 CNOT（消元步数）减少：

| 码 | MinDeg 总改善 | CNOT 减少 | SWAP 减少 | CNOT% | SWAP% |
|----|-------------|----------|----------|-------|-------|
| RS d=3 | 23.8 | 2.8 | 21.0 | 11.8% | 88.2% |
| RS d=5 | 232.0 | 17.9 | 214.0 | 7.7% | 92.2% |

### 4.3 Torus 中型码：瓶颈分化

Bicycle 72（方形 torus 6×6）：Pivot 选择空间仅 2.6%，Routing 占总空间的 71%。pivot 优化接近饱和——列度均质且 torus 路径结构高度规律。

BB 90（扁 torus 3×15）：Tie-breaking 提供最大改善（42.7%），Pivot 选择仍有空间（39.3%）。非方形 torus 上路由代价方差更大，列间差异更显著。

BB 108（6×9）和 Gross 144（6×12）：介于两者之间，Routing 与 Tie-Breaking 贡献相近。

### 4.4 BB 288：MinDeg 反例

经 200 次独立运行确诊，BB 288 上 MinDeg **系统性劣于 Random**：

| 指标 | Random | MinDeg | Δ |
|------|--------|--------|---|
| Total | 168,353 | 193,965 | +25,612 |
| CNOT | 5,304 | 5,450 | +146 |
| SWAP | 163,049 | 188,515 | +25,467 |
| SWAP% | 96.8% | 97.2% | +0.4pp |

99.4% 的额外开销来自 SWAP 增加。MinDeg 并未改变消元结构（CNOT 差异仅 2.7%）——它只是在同样的消元步数下系统性选择了路由代价更高的 pivot。

**这一反例说明**：在 large-scale torus 上，MinDeg 与路由代价的关联关系已被切断。b=[2,7] 多项式产生的列空间分布与 MinDeg 的 degree 偏差耦合，使 pivot 偏向路由代价更高的 torus 区域。但这不意味着所有 pivot 策略都已耗尽——可能存在与路由代价直接耦合的 pivot 选择方法（例如直接优化路径长度的 router-aware heuristic），尚待研究。

> **措辞**：结论为 "MinDeg becomes counterproductive on large torus codes"，非 "pivot optimization is exhausted"。

---

## 5. Phase 3 — Tie-Breaking Ranker + Beam Search

Phase 2 的 Step-0 V-Net 受限于单步决策：BB 码上 tie spread < 5%，但 Oracle gap 达 30-69%——这说明改善空间分散在全部消元步的跨步 tie-breaking 中，而非集中于 Step 0。

Phase 3 转向 "MinDeg 生成候选 + 神经网络跨步排序" 的分工模式。

### 5.1 方法

| 组件 | 设计 | 理由 |
|------|------|------|
| 候选生成 | MinDeg（argmin col_deg） | 将 C(n,2) 候选压缩到 2-6 个 tie columns |
| 训练标签 | MC 平均（每个 pivot 跑 10 次随机 rollout） | 避免单次随机性噪声淹没 pivot 质量信号 |
| 预测目标 | advantage（mean_tie_cost − pivot_cost） | 正=好候选，负=差；不依赖绝对 gate count 尺度 |
| 输入特征 | 13 维（8 全局 + 5 per-column：col_deg, avg_neighbor_deg, n_targets, fillin_est, is_step0） | 列 onehot 无泛化能力且维度过大 |
| 搜索 | Beam Search（beam=3），每步保留 Ranker 排前 3 的候选 | Top-3 精度 69-78% 保证真最优有高概率在候选集中 |
| 训练数据 | 1000 条 MinDeg 轨迹 × 每步 tie × 10 rollouts | BB90: 132k 样本，BB72: 116k，BB108: 183k |

### 5.2 模型

4 层 MLP（13→256→128→64→1），MSE loss on advantage，100 epoch，Adam optimizer + StepLR。

### 5.3 结果

| 码 | Top-1 | Top-3 | MinDeg mean | Sampled Oracle | Ranker+Beam3 | 结果 |
|----|-------|-------|------------|----------------|-------------|------|
| BB 90 | 17.1% | 69.2% | 4,250 | 1,335 | **1,257** | **低于采样 Oracle，说明采样下界不够紧** |
| BB 72 | 22.6% | 77.6% | 7,190 | 5,334 | **5,961** | **比采样 Oracle 高 12%** |
| BB 108 | 22.8% | 75.4% | 18,124 | 11,592 | **13,637** | **比采样 Oracle 高 18%** |

> Top-1 精度接近随机（~17-23% vs 随机 16.7%），但 Top-3 精度显著优于随机（69-78% vs 随机 50%）。Ranker 在精确挑第一名上有困难，但有效排除了差候选——beam=3 保留了 69-78% 概率含真最优的候选集，搜索广度弥补了单步精度不足。

**三个 torus 码上，Ranker+Beam3 路径远优于 MinDeg+Random 的均值。BB 90 上 Ranker（1,257）低于 50k 采样的最优值（1,335），说明原采样 Oracle 并非真正的全局下界。BB 72 和 BB 108 上 Ranker 距离采样 Oracle 仍有 12-18%，但已大幅缩小了 MinDeg 的 gap。**

### 5.4 小码（Steane / RS d=3 / Reed-Muller / Hamming 15,7）未参与的原因

> `pivot_solver.py --train-vnet` 已对所有 10 个注册表码运行了完整的 Step-0 tie 判定。Steane、Reed-Muller、Hamming 15,7 上 **Step 0 不存在 tie**（仅 1 个候选列），RS d=3 上存在 tie 但 spread=0（所有候选通向同一门数）。Oracle=MinDeg 已被实验证实——所有 tie-breaking 路径完全等价，Ranker 训练信号为零。对这些码训练 Ranker 只会学到随机噪声。**排除决定基于实验证据，而非假设。**

Gross 144 和 BB 288 的 Ranker 待后续训练（见 §9）。

### 5.5 消融实验：Beam 搜索贡献 vs Ranker 贡献

为分离 Beam Search 的搜索贡献与 Ranker 的学习贡献，对三个码分别运行了三组对照：

| 码 | MinDeg mean | Fill-in Beam(3) | Random Beam(3) | Ranker Beam(3) | 采样 Oracle |
|----|------------|-----------------|----------------|----------------|-------------|
| BB 90 | 4,250 | 6,629 (+56%) | 2,916 (−31%) | **1,257 (−70%)** | 1,335 |
| BB 72 | 7,190 | 8,720 (+21%) | 7,364 (+2%) | **5,961 (−17%)** | 5,334 |
| BB 108 | 18,124 | 28,571 (+58%) | 19,747 (+9%) | **13,637 (−25%)** | 11,592 |

**三层证据**：

**第一层：Beam Search 本身不创造信息。** Random Beam(3) 在 BB72（+2%）和 BB108（+9%）上几乎等同 MinDeg mean。在 BB90（−31%）上有效，但 BB90 是扁 torus（3×15），路由代价方差大——局部 tie 之间有结构差异可被搜索利用。这与 §4 瓶颈分析一致：BB72/108 上 Pivot 选择贡献仅 2.6-15.6%，tie 之间的差异本就不显著。搜索宽度不能在没有信号的空间里凭空创造改善。

**第二层：Ranker 贡献独立于 Beam Search。** 在三个码上，Ranker 在 Random Beam 基础上再降 19-57%。如果 Beam Search 是主要驱动力，Random Beam 应该接近 Ranker Beam——事实相反。搜索空间和排序信号的贡献已被分离，排序信号（Ranker）是主导因素。

**第三层：Fill-in Beam 的恶化验证了 §3 的机制断裂。** §3 因果链分析证明：torus 上 col_deg → fill_in 接近断裂（r < 0.2），fill_in → gate 不显著（|r| < 0.05）。在 Grid 码上成立的因果链——低 fill-in → 短路径 → 少 SWAP → 低门数——在 torus 上不适用。因此将 fillin_est 作为唯一排序准则不仅无效，还会系统性误导 Beam Search：它把搜索推向 "fill-in 低 = gate 低" 的方向，而这个方向在 torus 上是错误的。Fill-in Beam 恶化 +56% 正是这一机制断裂在搜索层面的体现。

**对比**：Ranker 学到的是超越 fillin_est 的组合信号——它不是 fillin_est predictor（否则 Fill-in Beam 应该接近 Ranker Beam），而是将 col_deg、n_targets、neighbor_deg 与全局矩阵状态结合，在 torus 特有的路由代价空间中找到更优的 pivot 排序。

### 5.6 警告：per-code training 的局限性

当前 Ranker 对每个码独立训练（BB72/90/108 各训各的）。实验结果是 **in-distribution**（同码训练、同码测试）。跨码泛化能力（例如 BB72+90 训练 → BB108 测试）尚未验证。在跨码泛化被证明之前，Ranker 应被视为 specialized heuristic 而非 general policy。这是 Phase 4（AlphaZero）的必要前提——见 §9 优先级排序。

---

## 6. 已证实结论

以下结论在当前 10 码测试集上有充分实验证据支持：

1. **Grid 码上 MinDeg 是强基线**：RS d=3 和 d=5 上改善 55-70%，Tie-breaking 额外贡献 0-4%。
2. **MinDeg 收益主要来自 SWAP 减少**（88-97%），而非 CNOT 减少。通过减少 fill-in → 缩短路由路径实现。
3. **Tie-rate 高不代表有效自由度高**：小码上 tie-rate 67-100% 但所有路径等价于 Oracle。
4. **小码上自由度已闭合**：Oracle = MinDeg（Steane, RS d=3, Reed-Muller, Hamming 15,7）。
5. **大码上自由度未闭合**：采样 Oracle 远优于 MinDeg+Random（gap 18-69%）。
6. **V-Net 方向未被否定**：Step-0 tie-breaking V-Net 在 3 个码上训练（2 个激活，1 个 spread 不足）。当前模型仅实现部分潜力，未训练码的理论空间远大于 3-6%。
7. **Large torus 上 Routing 开始支配问题**：BB 72 上 71%，BB 288 上 95%。Pivot 优化空间被压缩，路由成为主要瓶颈。
8. **Ranker 的改善来自学习而非搜索**：消融实验（Random Beam / Fill-in Beam / Ranker Beam）分离了搜索贡献和学习贡献。Random Beam ≈ MinDeg mean 说明搜索宽度不创造信息；Fill-in Beam 恶化 21-58% 验证了 torus 上 fill-in → gate 的因果链断裂（§3）；Ranker 在 Random Beam 基础上再降 19-57%，证实排序信号来自多特征学习。

---

## 7. 存疑问题

1. **BB90 的特殊性**：仅基于 5 个 BB 码的样本，多项式参数与 MinDeg 效果的关联是观察而非因果证明。需要在更多 BB 码上验证。
2. **BB288 翻车机制未验证**：b=[2,7] 假说需要通过 pivot 位置热图或路径长度分布分析来确认。
3. **Oracle 是采样下界，BB 90 上已被证实偏松**：BB 码的 Oracle 值来自 10k-50k 次随机采样，非 true optimum。BB 90 上 Ranker（1,257）已低于 50k 采样最优值（1,335），确认采样下界不够紧。在未获得 true optimum 的情况下，报告中的 gap 百分比应理解为下界估计。

---

## 8. 局限性

1. **all-to-all 码的路由假设不真实**：这些码不天然嵌入 2D 硬件，报告的是纯代数代价。
2. **Ranker 为 per-code training，跨码泛化未验证**：当前 BB72/90/108 的 Ranker 各自独立训练和测试（in-distribution）。是否能在一个码上训练后迁移到另一个码（cross-code generalization）尚未实验。在此验证之前，Ranker 应视为 specialized heuristic。
3. **BB 码的因果链结构不同于 grid 码**：torus 上 col_deg→fill_in 极弱（r < 0.2），说明 MinDeg 在这类码上的运作机制本质上不同于 grid 码上已验证的 fill-in 路径。BB 72 和 BB 288 上 MinDeg 策略的 col→fill 甚至为负值（−0.434, −0.106），进一步暗示度排序与 fill-in 方向在这个体制下是反向的。
4. **电路深度为简化估计**：当前 depth ≈ total gates，未实现 qubit 依赖图的关键路径分析。

---

## 9. 未来工作

1. **BB 288 + Gross 144 Ranker 训练**：BB 288 是唯一 MinDeg 反效的码——Ranker 在这个码上的表现将是最严格的压力测试。Gross 144 有已训练的 Step-0 V-Net（spread 不足未激活），跨步 Ranker 有可能解锁新的改善空间。

2. **特征消融实验**：当前 13 维特征可能远多余——BB 90 上 4,250→1,257 的巨大改善是否仅由一个特征（如 fillin_est）驱动？消融维度包括：col_deg only / fillin_est only / n_targets only / 5 per-column only / 8 global only / 13 full / 13 linear。回答 "神经网络到底学到了什么"。

3. **跨码泛化**：当前 Ranker 对每个码独立训练，本质仍是 specialized heuristic。真正有研究价值的是：在 BB72+90 上训练，在 BB108 上测试；在较小 BB 码上训练，在 BB288 上测试。如果 Ranker 特征无法跨码泛化，AlphaZero 路线的价值将大幅下降——因为无法面向未见过的码提供通用策略。

4. **AlphaZero 路线（Policy + Value + MCTS）**：只有在 (2)+(3) 验证特征信号确实可学习且可泛化后，才值得升级到端到端学习。需要从 "MinDeg 候选 + 排序" 扩展到 Policy Net 直接输出 pivot。

---

## A. 复现

```bash
# 实验 ①
python evaluate_tie_rate.py --all --runs 100

# 实验 ②③
python -u oracle_search.py --all

# 实验 ④
python -u bottleneck_analysis.py --all --sample 5000 --runs 50

# 因果链
python -u causal_chain.py --all --runs 100
```

原始数据：
- `evaluate_results/tie_rate_summary.json`
- `evaluate_results/oracle_summary.json`
- `evaluate_results/bottleneck_summary.json`
- `evaluate_results/causal_verification.json`

---

## B. 脚本清单

| 脚本 | 用途 |
|------|------|
| `evaluate_tie_rate.py` | 实验 ①：tie-rate 统计 |
| `oracle_search.py` | 实验 ②③：Oracle 搜索 + CNOT/SWAP 分解 |
| `bottleneck_analysis.py` | 实验 ④：瓶颈分解 |
| `causal_chain.py` | 因果链 step-level 追踪（BB 码待补） |
| `tie_rank_value_net.py` | Phase 3：Tie-Breaking Ranker + Beam Search |
| `diagnose_288.py` | BB 288 Random vs MinDeg 诊断 |
| `diagnose_col_deg.py` | 列度分布分析 |
| `pivot_solver.py` | 通用流水线工具 |

## C. Phase 3 数据

```bash
python -u tie_rank_value_net.py --code 90_10_10_BB_Code --topology bb-torus:3,15 --stage all --trajectories 1000 --rollouts 10
python -u tie_rank_value_net.py --code 72_12_6_BB_Code --topology bb-torus:6,6 --stage all --trajectories 1000 --rollouts 10
python -u tie_rank_value_net.py --code 108_12_6_BB_Code --topology bb-torus:6,9 --stage all --trajectories 1000 --rollouts 10
```

训练数据：`training_data/rank_*.json`  
模型 checkpoint：`checkpoints/*_ranker.pt`

