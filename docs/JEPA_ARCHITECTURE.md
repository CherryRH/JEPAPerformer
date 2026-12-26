# Piano-JEPA 核心架构文档

本文档深入说明 **JEPAPerformer** 项目所采用的轻量化 **JEPA（Joint-Embedding Predictive Architecture，联合嵌入预测架构）** 设计原理、数学公式、与近期前沿工作（浙大 **INTACT** / **SADL** / **INTACT-Zero** 与天大 **Roll-JEPA**）的对应关系，以及它在虚拟钢琴演奏场景下的工程实现。

> **设计目标**：在单张消费级显卡（如本机 **RTX 3060 Laptop 6GB**）上，仅用纯仿真物理轨迹训练一个 **~1.2M 参数**的小模型，实现 **毫秒级（< 2ms）免搜索实时钢琴演奏**，并具备对未见曲目的**零样本视奏（Zero-shot Sight-Reading）**能力。

---

## 1. 整体数据流与架构总览

与“把图像像素一帧一帧生成出来”的视频世界模型不同，**Piano-JEPA 只在紧凑的潜空间（Latent Space）中预测物理状态演化**，并通过**同构意图-动作映射（Isomorphic Intent-to-Action）**直接把乐谱转化为可执行关节动作。

```mermaid
flowchart LR
    subgraph Input["输入观测与乐谱条件"]
        S["物理状态 s_t (50D)<br/>关节位置/速度 + 琴键深度/速度<br/>指尖高度 + 接触力"]
        R["未来乐谱窗口 R_t (16×5)<br/>未来 0.8s 的 Piano Roll"]
        A["动作序列 a_{t:t+H} (H×12)<br/>手腕 + 五指 MCP/PIP 目标"]
    end

    subgraph Enc["编码与防坍缩 (SADL)"]
        E["StateEncoder E_θ<br/>(Residual MLP)"]
        ET["EMA TargetEncoder Ē<br/>(stop-grad)"]
        P["Projector P_φ<br/>(BatchNorm MLP)"]
    end

    subgraph WM["世界模型预测 (Roll-JEPA)"]
        PRED["LatentPredictor F_ψ<br/>(GRUCell + Residual Δz)"]
    end

    subgraph Control["免搜索控制 (INTACT)"]
        G["ScoreIntentEncoder G_ω<br/>(Conv1D + Residual MLP)"]
        I["IsomorphicIntentToAction I_η<br/>(共享权重骨干)"]
    end

    S --> E --> Z["潜状态 z_t (128D)"]
    Z --> P --> U["投影 u_t (128D)"]
    U -.->|"SADL 供需防坍缩<br/>(仅在 k < q 时约束 E_θ)"| Z

    Z --> PRED
    A --> PRED
    PRED --> ZHAT["预测潜轨迹 ẑ_{t+1:t+H}"]
    S -.->|"未来状态 s_{t+1:t+H}"| ET --> ZTGT["目标潜轨迹 z_{t+1:t+H}"]
    ZHAT <-->|"L_pred (SmoothL1 + Cos)"| ZTGT

    Z --> G
    R --> G
    G --> ZG["目标意图 Δz_goal (128D)"]
    ZTGT -.->|"物理意图 Δz_phys = z_{t+1} - z_t"| ZG

    Z --> I
    ZG -->|"部署时推理路径 (<2ms)"| I
    I --> AOUT["输出动作 a_t (12D)"]
```

### 各模块代码位置与张量维度

| 模块 | 代码类（[model.py](file:///home/crh/Projects/JEPAPerformer/jepa_performer/jepa/model.py)） | 输入维度 | 输出维度 | 作用 |
| :--- | :--- | :--- | :--- | :--- |
| 状态编码器 $E_\theta$ | `StateEncoder` | `(B, 50)` | `(B, 128)` | 将 MuJoCo 物理状态映射到潜空间 $z_t$ |
| 目标编码器 $\bar{E}$ | `target_encoder` (EMA) | `(B*H, 50)` | `(B, H, 128)` | 提供稳定的停止梯度未来潜表征目标（动量 `0.99`） |
| 投影头 $P_\phi$ | `Projector` | `(B, 128)` | `(B, 128)` | 暴露 BatchNorm 归一化下的表征坍缩供需几何 |
| 潜空间预测器 $F_\psi$ | `LatentPredictor` | `(B, 128), (B, 8, 12)` | `(B, 8, 128)` | 在潜空间向前滚动预测未来 8 步（160ms）动力学 |
| 乐谱意图编码器 $G_\omega$ | `ScoreIntentEncoder` | `(B, 128), (B, 16, 5)` | `(B, 128)` | 将未来 0.8s 乐谱窗口翻译为潜空间意图 $\Delta z^{\text{goal}}$ |
| 同构意图-动作头 $I_\eta$ | `IsomorphicIntentToAction` | `(B, 128), (B, 128)` | `(B, 12)` | 物理逆动力学与免搜索演奏策略**共享同一网络** |
| 诊断探针 | `key_probe` | `(B, 128)` | `(B, 5)` | 线性探针，检验触键接触状态是否被清晰编码进 $z_t$ |

---

## 2. 三个核心机制详解

### 2.1 SADL（Supply And Demand Loss）防表征坍缩

**痛点**：JEPA 最容易出现的训练失败是**表征坍缩（Representation Collapse）**——编码器偷懒把所有不同的输入（如手指悬空 vs 琴键按到底）都编码成几乎一样的向量。传统方法常在带 `BatchNorm` 的投影头 $P_\phi$ 输出端加方差/均匀性正则化，但 `BatchNorm` 会暗中放大微弱残差，让上游编码器 $E_\theta$ 实际上已经在低秩子空间悄悄坍缩。

**本项目的实现**（[losses.py](file:///home/crh/Projects/JEPAPerformer/jepa_performer/jepa/losses.py)）：

分别计算上游编码器表征 $z$ 与下游投影输出 $u$ 的协方差矩阵 participation ratio（可微有效秩代理）：

$$
k(z) = \frac{\left(\operatorname{tr}(\Sigma_z)\right)^2}{\|\Sigma_z\|_F^2}, \qquad
q(u) = \operatorname{stopgrad}\!\left(\frac{\left(\operatorname{tr}(\Sigma_u)\right)^2}{\|\Sigma_u\|_F^2}\right)
$$

其中：
- **Supply（供给 $k$）**：上游编码器 $E_\theta$ 实际提供的有效特征维数；
- **Demand（需求 $q$）**：投影头 $P_\phi$ 输出端表现出的有效维数需求。

**SADL 损失**：仅在供给不足（$k < q$）时直接惩罚上游编码器：

$$
\mathcal{L}_{\text{SADL}} = 2.0 \cdot \frac{\operatorname{ReLU}(q - k)}{D}
+ 0.5 \cdot \operatorname{mean}\!\left(\operatorname{ReLU}(1 - \sigma_z)\right)
+ 0.25 \cdot \operatorname{mean}\!\left(\operatorname{ReLU}(1 - \sigma_u)\right)
+ 0.1 \cdot \operatorname{mean}\!\left(\Sigma_{z, i \neq j}^2\right)
$$

同时，训练日志每个 Epoch 会监控真实的奇异值**有效秩（Effective Rank）**：

$$
\operatorname{erank}(Z) = \exp\!\left(-\sum_i p_i \log p_i\right), \quad p_i = \frac{\sigma_i}{\sum_j \sigma_j}
$$

如果 `erank` 稳定保持在较高数值（而非跌向 `1.0`），就证明潜空间没有坍缩。

---

### 2.2 Roll-JEPA 式多步潜空间预测

传统单步预测容易在多步滚动时产生误差累积。本项目的 `LatentPredictor` 使用 **GRUCell + 残差增量** 在潜空间连续滚动 $H = 8$ 步（对应 50Hz 下的 `160 ms`）：

$$
h_{t+k} = \operatorname{GRUCell}(\phi_a(a_{t+k}), \hat{z}_{t+k}), \qquad
\hat{z}_{t+k+1} = \hat{z}_{t+k} + f_\Delta(h_{t+k})
$$

预测目标来自 EMA 目标编码器 $\bar{E}$（无梯度回传）：

$$
\mathcal{L}_{\text{pred}} = \operatorname{SmoothL1}(\hat{z}_{t+1:t+H}, z^{\text{tgt}}_{t+1:t+H})
+ 0.5 \cdot \left(1 - \cos(\hat{z}_{t+1:t+H}, z^{\text{tgt}}_{t+1:t+H})\right)
$$

这迫使编码器保留对“手指发力 → 琴键下沉 → 触键回弹”真正关键的物理因果信息。

---

### 2.3 INTACT 同构意图-动作映射（免搜索实时演奏）

**痛点**：标准世界模型在部署时要做逆向控制（“为了按响 E4，下一帧手指怎么动？”），通常需要 CEM（交叉熵方法）在测试时采样成千上万条轨迹，单步延迟高达数百毫秒甚至秒级，根本跟不上音乐节拍。

**本项目的实现**：在离线训练阶段同时对齐两条共享**同一个网络 $I_\eta$** 的路径：

1. **物理逆动力学路径（Physical Intent → Action）**：
   真实发生的状态变化定义物理意图 $\Delta z^{\text{phys}}_t = \operatorname{stopgrad}(z^{\text{tgt}}_{t+1} - z_t)$：
   $$
   \hat{a}^{\text{inv}}_t = I_\eta(z_t, \Delta z^{\text{phys}}_t), \qquad
   \mathcal{L}_{\text{inv}} = \operatorname{SmoothL1}(\hat{a}^{\text{inv}}_t, a_t)
   $$

2. **乐谱意图对齐路径（Score Intent → Action）**：
   用 1D 卷积网络编码**未来 16 步乐谱窗口 $R_t$**（覆盖未来 `0.8s` 的音符起始、时值和力度）：
   $$
   \Delta z^{\text{goal}}_t = G_\omega(z_t, R_t)
   $$
   强迫乐谱意图与物理意图在潜空间同构对齐：
   $$
   \mathcal{L}_{\text{intent}} = \operatorname{SmoothL1}(\Delta z^{\text{goal}}_t, \Delta z^{\text{phys}}_t)
   + 0.5 \cdot \left(1 - \cos(\Delta z^{\text{goal}}_t, \Delta z^{\text{phys}}_t)\right)
   $$
   并让共享头 $I_\eta$ 直接从乐谱意图输出可执行动作：
   $$
   \hat{a}^{\text{pol}}_t = I_\eta(z_t, \Delta z^{\text{goal}}_t), \qquad
   \mathcal{L}_{\text{pol}} = \operatorname{SmoothL1}(\hat{a}^{\text{pol}}_t, a_t)
   $$

**推理部署（Search-Free）**：

```text
s_t (50D) ──► E_θ ──► z_t (128D) ──┐
                                   ├──► G_ω ──► Δz_goal ──┐
R_t (16×5) ────────────────────────┘                      ├──► I_η ──► a_t (12D)
z_t ──────────────────────────────────────────────────────┘
```

**全程无搜索、无采样规划**，单次前向推理在 CPU 上通常只需 **< 2 ms**，轻松跑满 `50 Hz` 物理闭环。

---

## 3. 总训练目标与权重配置

在 [train.py](file:///home/crh/Projects/JEPAPerformer/jepa_performer/jepa/train.py) 中，联合优化目标为：

$$
\mathcal{L} =
1.0 \cdot \mathcal{L}_{\text{pred}}
+ 0.35 \cdot \mathcal{L}_{\text{SADL}}
+ 0.8 \cdot \mathcal{L}_{\text{inv}}
+ 0.8 \cdot \mathcal{L}_{\text{intent}}
+ 2.0 \cdot \mathcal{L}_{\text{pol}}
+ 0.15 \cdot \mathcal{L}_{\text{probe}}
$$

- **状态模态设计**：当前阶段输入 `obs` 为 50 维归一化物理状态向量：
  - 手腕位置与速度 (`2 + 2`)
  - 5 根手指 MCP/PIP 关节位置与速度 (`10 + 10`)
  - 5 个目标琴键归一化深度、角速度、按压标记 (`5 + 5 + 5`)
  - 5 个指尖相对键面高度 (`5`)
  - 5 个指尖归一化接触力 (`5`)
  - 整体按压占比 (`1`)
- **动作空间**：`act` 为 12 维归一化关节目标（手腕 z、手腕 roll、5 根手指 MCP/PIP）。

---

## 4. 为什么与机械臂 JEPA 不完全相同？

| 维度 | 机械臂操作（如 INTACT-Zero） | 虚拟钢琴（Piano-JEPA） |
| :--- | :--- | :--- |
| **目标表示** | 一张静态目标图像 $z_g$ | 随时间滑动的**乐谱窗口** $R_{t:t+16}$（含节拍、时值、力度、和弦） |
| **实时性要求** | 容许几十 ms 响应 | 强节拍约束，必须在 `20 ms`（50Hz）内精准下键与抬键 |
| **接触物理特性** | 抓握-搬运连续接触 | 高频瞬态击键、回弹、反复同音连击 |
| **泛化验证方式** | 不同摆位/干扰下重抓 | **未见曲目零样本视奏**（训练集严格剔除《欢乐颂》《玛丽有只小羊羔》） |

---

## 5. 数据集采集与零样本评估设计

在 [collect.py](file:///home/crh/Projects/JEPAPerformer/jepa_performer/jepa/collect.py) 中，全部训练数据由 MuJoCo 纯仿真自动生成（零人工标注）：
1. **四大程序化乐句风格**：级进/跳进旋律、音阶往返、单音/双音/三和弦混合、同音反复断奏；
2. **节奏与力度域随机化**：BPM 在 `80–136` 随机采样，目标力度在 `0.32–0.96` 随机采样；
3. **动作探索噪声**：约 `25%` 的训练轨迹注入平滑 AR(1) 关节扰动，使世界模型见识非完美触键与恢复过程；
4. **严格留出测试曲目**：`ode_to_joy`（欢乐颂）和 `mary_lamb`（玛丽有只小羊羔）**完全不进入训练集**，仅用于 [eval.py](file:///home/crh/Projects/JEPAPerformer/jepa_performer/jepa/eval.py) 的零样本视奏评测。

---

## 6. 常用命令速查

```bash
# 1. 批量采集 MuJoCo 仿真轨迹
PYTHONPATH=. .venv/bin/python -m jepa_performer.jepa.collect --train-eps 160 --val-eps 24

# 2. 训练 Piano-JEPA（自动检测 CUDA / RTX 3060）
PYTHONPATH=. .venv/bin/python -m jepa_performer.jepa.train --epochs 40 --batch-size 256

# 3. 零样本视奏评测（含未见曲目）
PYTHONPATH=. .venv/bin/python -m jepa_performer.jepa.eval

# 4. 启动统一 Web 工作台并切换至「JEPA 策略演奏」模式
PYTHONPATH=. .venv/bin/python run_workbench.py
```

---

## 7. 当前版本实测结果（Stage-2 Baseline）

使用 `160` 条纯仿真训练轨迹（`84,784` 个训练窗口）与 `24` 条验证轨迹（`11,577` 个窗口），在 **RTX 3060 Laptop 6GB** 上训练 `40` 个 Epoch（总耗时 `737.5 s` ≈ 12 分钟），模型参数量 **`1,324,273`（1.32M）**：

### 7.1 防坍缩与收敛指标

| 指标 | Epoch 1 | Epoch 20 | Epoch 40 | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| `val_action_mae` (rad) | `0.0125` | `0.0051` | **`0.0031`** | 12 关节平均物理误差持续平滑下降 |
| `erank`（有效秩） | `31.3` | `27.9` | **`30.7`** | 始终保持高有效秩，零表征坍缩 |
| `supply_k` / `demand_q` | `7.0 / 5.8` | `14.3 / 8.4` | **`16.9 / 8.3`** | 上游供给持续覆盖下游投影需求 |

### 7.2 MuJoCo 闭环零样本视奏评测（CPU 推理延迟 `0.84 ms`）

| 曲目 | 划分 | Frame F1 | 命中音符 | 误触 | 平均时延误差 | 物理力度范围 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| C大调五指音阶 | 域内 | `0.9637` | `19/19` | `0` | `24.2 ms` | `0.29–0.88` |
| **欢乐颂 (Ode to Joy)** | **零样本（未见）** | **`0.9728`** | **`30/30`** | **`0`** | `21.1 ms` | `0.46–0.81` |
| **玛丽有只小羊羔** | **零样本（未见）** | **`0.9730`** | **`26/26`** | **`0`** | `22.3 ms` | `0.51–0.82` |
| 小蜜蜂 | 域内 | `0.9759` | `24/24` | `0` | `21.5 ms` | `0.45–0.82` |
| 分解和弦与齐奏 | 域内 | `0.9863` | `23/23` | `0` | `19.1 ms` | `0.44–0.84` |

- **全曲库平均 Frame F1**：**`0.9743`**（122/122 音符全部命中，0 误触）
- **未见曲目 Zero-Shot F1**：**`0.9729`**
- **单步免搜索推理延迟（CPU）**：**`0.84 ms`**（远低于 50Hz 所需的 `20 ms` 预算）

---

## 8. Stage-3 扩展：25 键双八度（C3–C5）+ 14-DoF 横向滑移右手

在保持“**可控手部建模 + 按需分配自由度**”的前提下，项目在 [piano_25key](file:///home/crh/Projects/JEPAPerformer/jepa_performer/instruments/piano_25key/) 中将环境扩展到了完整双八度 **25 键（15 白键 + 10 黑键）**：

| 维度 | Stage-1/2（5 键固定手） | Stage-3（25 键滑移手） |
| :--- | :---: | :---: |
| 琴键数 / 音域 | 13 实体键 / 5 激活键（C4–G4） | **25 全激活黑白键（C3–C5）** |
| 手部自由度 | `12-DoF`（腕部 z/roll + 五指） | **`14-DoF`**（新增 `wrist_x` 横移 + `wrist_y` 黑键前伸） |
| 状态维度 `obs` | `50D` | **`114D`** |
| 模型参数量 | `1.32M` | **`1.35M`**（完全复用同一套 `PianoJEPA` 类） |
| CPU 推理延迟 | `0.84 ms` | **`0.65 ms`** |

### 8.1 物理基线（含自动规划与黑键前伸）表现

| 曲目 | 划分 | Frame F1 | 命中音符 | 误触 | 平均时延误差 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| C大调双八度音阶 | 域内 | `0.9591` | `29/29` | `0` | **`8.1 ms`** |
| **小星星 (C4–A4)** | **零样本留出** | **`0.9483`** | **`35/35`** | `0` | **`12.9 ms`** |
| **卡农主题 (C3–G4)** | **零样本留出** | **`0.9420`** | **`23/23`** | `0` | `26.7 ms` |
| G大调旋律（含 F# 黑键） | 域内 | `0.9498` | `16/16` | `0` | `16.8 ms` |
| 双八度琶音跨越 | 域内 | `0.9394` | `13/13` | `0` | `39.2 ms` |

### 8.2 25-Key Piano-JEPA 架构演进与实验对比（v1 → v2）

在最初的 v1（纯绝对坐标 `16×25` 乐谱 + 无把位规划）上，模型虽然离线误差很低，但闭环零样本 F1 仅 `0.19`。通过系统性诊断，我们完成了 **Position-Aware Egocentric Piano-JEPA v2**（[model_25.py](file:///home/crh/Projects/JEPAPerformer/jepa_performer/jepa/model_25.py)）三大核心升级：

1. **乐句级动态规划把位（Viterbi DP Hand-Position Planner）**：在覆盖 C3–C5 的 **11 个五指把位** 上最小化换把次数。把位内手腕静止、**五指 `[0, 1, 2, 3, 4]` 独立协同演奏**，仅在乐句超出当前 5 键音域时平滑换把（整首《小星星》仅换把 4 次）。
2. **长视野乐句前瞻（`24 × 0.08s = 1.92s`）+ 无参数手心相对投影（`EgocentricScoreProjection`）**：
   - 给定当前物理手腕坐标 $x_{\text{wrist}}$，通过锐高斯核将 25 键绝对乐谱实时投影到 5 根手指正下方白键、左右相邻黑键（`±12mm`）以及左右溢出信号（`left_overflow / right_overflow`），形成 `21D` **平移等变**的手心相对特征；
   - 在任意把位下，“按响无名指正下方的白键”具有完全一致的表征，彻底避免死记硬背 `11 × 25` 绝对组合。
3. **残差手腕位移（`Δwrist_x, Δwrist_y`）+ 11 类把位潜空间辅助头**：把位保持时的目标位移严格为 `0.000`，消除闭环稳态漂移；验证集把位分类准确率达 **`98.5%`**。

#### 闭环零样本评测对比（v1 vs v2，纯离线仿真训练，无 DAgger）

| 实验版本 | 核心架构 | 参数量 | `erank` | `twinkle_25` (零样本) | `canon_melody` (零样本) | `scale_2oct` | `g_major` (含黑键) | **Zero-Shot 平均 F1** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v1-R1 | 绝对坐标 + 贪心多指 | `1.35M` | `38.1` | `0.1231` (5/35) | `0.0347` (1/23) | `0.0317` | `0.0000` | `0.0789` |
| v1-R2 | 绝对坐标 + 单中指戳键 | `1.35M` | `42.8` | `0.1691` (6/35) | `0.2109` (5/23) | `0.3494` | `0.0516` | `0.1900` |
| **v2 (当前)** | **DP 把位 + 手心相对等变投影 + 残差手腕** | **`1.24M`** | **`41.2`** | **`0.9405` (35/35)** | **`0.8803` (21/23)** | **`0.8720` (26/29)** | **`0.8611` (13/16)** | **`0.9104`** |

- **所有 4 首旋律与音阶曲目中，JEPA v2 均自主调用了全部 5 根手指 `[0, 1, 2, 3, 4]`**，在把位内稳定弹奏并跨乐句平滑换把；
- **CPU 免搜索推理延迟仅 `1.51 ms`**（单帧 50Hz 预算 `20 ms` 的 7.5%）；
- 唯一偏弱的是连续跨双八度极端大跳的 `arpeggio_two_oct`（F1 `0.5908`），后续若增加大跳乐句采样比例或补充 1 轮闭环微调即可进一步拉齐。

---

## 9. Stage-4 里程碑：88 键全钢琴 +《哈农》无专家把位自发涌现（Route A）

为彻底打破离线模仿的上限，我们在 [piano_88key](file:///home/crh/Projects/JEPAPerformer/jepa_performer/instruments/piano_88key/) 中构建了标准 **88 键全尺寸钢琴（A0–C8）+ 16-DoF 含拇/小指横向微张右手**，并内置标准 **《哈农练指法》No.1–20 右手曲库**（No.1–15 训练，No.16–20 零样本测试）。

**全程零 DP 把位规划、零专家轨迹、零指法标注**，分两阶段完成涌现：

```mermaid
flowchart LR
    subgraph P1["阶段 1：纯自监督 JEPA 世界模型预训练 (零乐谱/零专家)"]
        B["随机物理探索<br/>31,500 帧 (88 键)"] --> E["StateEncoder E_θ<br/>77D → 128D"]
        E --> SADL["SADL 防坍缩<br/>erank = 40.3"]
        E --> WM["Roll-JEPA 8 步预测<br/>pred = 0.0772"]
    end

    subgraph P2["阶段 2：指法无关 + 能量最小化闭环 RL (PPO)"]
        E -->|"冻结/低学习率微调 z_t"| AC["JEPA-RL 策略网络<br/>(0.88M 参数 · 1.07ms)"]
        SC["手心等变乐谱前瞻<br/>8 步 × 8D = 64D"] --> AC
        AC -->|"16-DoF 动作<br/>含 Δwrist_x 与拇/小指外展"| ENV["88 键 MuJoCo 物理环境"]
        ENV -->|"R = 命中 − 误触 + 最近指势能<br/>− 0.65·v_wrist² − 平滑能耗"| AC
    end
```

### 9.1 能量最小化诱导“把位涌现”的实时相变

在 8 进程 MuJoCo + RTX 3060 PPO（`450,560` 步，仅耗时 `10.7 分钟`）中，我们清晰观测到了**无专家把位涌现相变**：

| 训练进度 | 平均奖励 | 训练 F1 | 自主调用手指数 | 每音符手腕位移 | 物理行为 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Upd 015 (30k 步) | `+0.36` | `0.005` | `5.0 / 5` | `548.4 mm/note` | 手腕大幅盲目乱扫 |
| Upd 075 (153k 步) | `+0.48` | `0.118` | `5.0 / 5` | `79.9 mm/note` | **相变拐点**：开始稳定手腕 |
| Upd 120 (245k 步) | `+1.28` | `0.671` | `5.0 / 5` | `36.3 mm/note` | 自发形成五指分工与把位保持 |
| Upd 210 (430k 步) | `+1.60` | `0.795` | `5.0 / 5` | **`34.0 mm/note`** | 手腕能耗下降 **16 倍** |

### 9.2 88 键《哈农》确定性闭环零样本评测（CPU 延迟 `1.07 ms`）

| 练习曲 | 划分 | Frame F1 | 命中音符 | 误触 | 自主使用手指 | 每音符手腕位移 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 哈农 No.1（1–2 指扩指） | 训练集 | **`0.8865`** | `64/65` | `3` | `[1, 2, 3, 4]` | `27.6 mm` |
| 哈农 No.2（3–4 指独立） | 训练集 | **`0.8636`** | `64/65` | **`0`** | **`[0, 1, 2, 3, 4]`** | `29.4 mm` |
| 哈农 No.8（三度交替） | 训练集 | **`0.9003`** | `64/65` | `2` | `[1, 2, 3, 4]` | `28.9 mm` |
| **哈农 No.16** | **零样本（未见）** | **`0.8501`** | **`65/65`** | `8` | `[1, 2, 3, 4]` | **`25.9 mm`** |
| **哈农 No.17** | **零样本（未见）** | **`0.8709`** | `62/65` | `9` | `[1, 2, 3, 4]` | `27.9 mm` |
| **哈农 No.18** | **零样本（未见）** | **`0.8711`** | `58/65` | `4` | `[1, 2, 3, 4]` | `28.8 mm` |
| **哈农 No.19** | **零样本（未见）** | **`0.7952`** | `56/65` | `9` | **`[0, 1, 2, 3, 4]`** | `33.0 mm` |
| **哈农 No.20** | **零样本（未见）** | **`0.8111`** | `57/65` | `5` | **`[0, 1, 2, 3, 4]`** | `33.2 mm` |

- **全曲平均 Frame F1**：**`0.8506`**；**未见曲目（Hanon No.16–20）Zero-Shot 平均 F1**：**`0.8397`**；
- **完全证实了你的核心猜想**：不写任何 DP 把位规则、不指定任何指法，仅依靠 **JEPA 自监督物理表征 + 能量最小化闭环优化**，小模型（`0.88M` 参数）就能在 88 键全钢琴上**自发涌现出稳定的把位与多指协同演奏**！

---

## 10. 后续演进方向

1. **阶段 3A（多八度移手）**：从固定五音扩展到 25 键（2 个八度），增加手腕水平平移 DoF 与指法规划条件。
2. **阶段 3B（视觉模态接入）**：仿照 INTACT-Zero 增加轻量顶视 CNN/ResNet 视觉编码器（如 `64×64`），让模型直接“看画面”弹琴。
3. **阶段 3C（多乐器统一世界模型）**：复用 `BaseInstrumentEnv` 接口，将同一套 `SADL + Roll-JEPA + INTACT` 框架迁移到木琴、打击鼓组等新乐器。
4. **阶段 3D（在线微调与闭环强化）**：在纯世界模型潜空间里做轻量化想象（Imagination）微调，进一步压低快歌连击的时延误差。
