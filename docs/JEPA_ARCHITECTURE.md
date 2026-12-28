# Piano-JEPA 当前架构文档

本文档直接描述仓库当前的生效实现：基于 **88 键全尺寸钢琴（A0–C8）+ `bio22`（22-DoF 灵巧右手）** 的 **INTACT-Zero** 模型（[intact_zero_88.py](../jepa_performer/jepa/intact_zero_88.py)）及统一评测套件（[benchmark.py](../jepa_performer/jepa/benchmark.py)）。

- 工程规范与命令：[AGENTS.md](../AGENTS.md)
- 历史演进归档：[HISTORY.md](HISTORY.md)

---

## 1. 整体数据流

系统在 `128D` 潜空间中学习钢琴-灵巧手动力学，通过**冻结世界模型与逆动力学头上的可微潜空间想象**训练乐谱意图编码器 $G_\omega$，部署时无需规划或搜索即可单步输出 `22D` 动作。

```mermaid
flowchart LR
    subgraph Env["88 键 MuJoCo 环境 (50Hz, bio22)"]
        S["物理状态 s_t (136D)<br/>腕/指位置与速度 + 指尖位姿/力/垂速<br/>局部15键深度/速度/触发 + prev_act"]
        SC["乐谱前瞻 c_t (218D)<br/>6步前瞻 × 35D + 8D 时序提示"]
    end

    subgraph WM["JEPA 世界模型"]
        E["编码器 E_θ<br/>136D → 128D"]
        ET["EMA 目标编码器 Ē<br/>(stop-grad, m=0.99)"]
        P["投影头 P_φ<br/>(SADL 防坍缩)"]
        F["潜空间预测器 F_ψ<br/>(GRUCell, H=8 / 160ms)"]
        PR["物理探针<br/>key_depth(15) / wrist_v(3) / tip_x(5)"]
    end

    subgraph Control["INTACT 免搜索控制"]
        G["乐谱意图编码器 G_ω<br/>(z_t, c_t) → Δz_goal (128D)"]
        I["同构意图-动作头 I_η<br/>(z_t, Δz) → a_t (22D)<br/>逆动力学与策略共享权重"]
    end

    S --> E --> Z["潜状态 z_t (128D)"]
    Z --> P -.->|"SADL 约束"| Z
    Z --> F --> ZHAT["预测轨迹 ẑ_{t+1:t+8}"]
    S -.->|"未来真实状态"| ET --> ZTGT["目标轨迹 z̄_{t+1:t+8}"]
    ZHAT <-->|"Roll-JEPA 损失"| ZTGT
    ZHAT --> PR

    Z --> G
    SC --> G
    G --> DZG["Δz_goal"]
    DZG --> I --> ACT["动作 a_t (22D)"]
    ACT -.->|"可微想象梯度回传至 G_ω"| F
```

---

## 2. 物理环境与张量契约

### 2.1 环境模块（[piano_88key/](../jepa_performer/instruments/piano_88key/)）

| 文件 | 职责 | 关键契约 |
| :--- | :--- | :--- |
| [hands.py](../jepa_performer/instruments/piano_88key/hands.py) | 手部后端（`bio22` 默认 / `legacy16` / `shadow22` 槽位） | `ACT_DIM_22=22`：腕部 5-DoF + 拇指 5-DoF + 其余四指各 3-DoF（含外展）；`WRIST_ORIGIN_22=(0, -0.154, 0.074)`，`WRIST_Y_RANGE_22=(-0.016, 0.088)`，五指均可独立触发并释放白键与黑键 |
| [scene_builder.py](../jepa_performer/instruments/piano_88key/scene_builder.py) | 88 键全尺寸 MJCF 场景构建 | 52 白键 + 36 黑键，按 `hand_type` 挂载手部 |
| [env.py](../jepa_performer/instruments/piano_88key/env.py) | 50Hz（`dt=0.02s`）闭环环境 | 输出 `136D` 平移等变观测，支持初始化手腕随机偏移 |
| [hanon.py](../jepa_performer/instruments/piano_88key/hanon.py) | 评测曲库、`218D` 乐谱特征与指标统计 | 14 首评测曲；`P2_SCORE_DIM=218`（6 个前瞻时刻 `[0, 0.02, 0.06, 0.14, 0.26, 0.44s]` × `35D` + `8D` 全局时序）；`PerformanceTracker88` |
| [curriculum.py](../jepa_performer/instruments/piano_88key/curriculum.py) | 程序化训练课程 | 12 大小调随机生成连奏、分解和弦、柱式和弦、琶音，与评测曲完全隔离 |

### 2.2 `136D` 观测向量布局（`bio22`）

| 索引范围 | 维度 | 字段 | 说明 |
| :--- | :---: | :--- | :--- |
| `0..4` | `5` | `wrist_q_equiv` | 手腕 5-DoF，`wrist_x` 取相对最近琴键的局部偏移 `wrist_x_local` |
| `5..9` | `5` | `wrist_v` | 手腕 5-DoF 速度 |
| `10..26` | `17` | `finger_q` | 五指关节位置（拇指 5 + 其余四指 12） |
| `27..43` | `17` | `finger_v` | 五指关节速度 |
| `44..48` | `5` | `tip_heights` | 五指指尖相对键面的高度 |
| `49..53` | `5` | `tip_x_rel` | 五指指尖相对手腕的横向偏移 |
| `54..58` | `5` | `tip_y_rel` | 五指指尖相对手腕的前后偏移 |
| `59..63` | `5` | `forces_norm` | 五指归一化接触力 |
| `64..78` | `15` | `local_depths` | 以腕部最近键为中心的局部 15 键归一化按压深度 |
| `79..93` | `15` | `local_pressed` | 局部 15 键二值触发状态 |
| `94..115` | `22` | `prev_act_norm` | 上一步归一化控制目标（`wrist_x` 以位移 `/0.022` 表示） |
| `116..130` | `15` | `local_key_vels` | 局部 15 键角速度（`/6.0` 裁剪至 `[-1.5, 1.5]`） |
| `131..135` | `5` | `tip_z_vels` | 五指指尖垂向速度（裁剪至 `[-2.0, 2.0]`） |

### 2.3 `22D` 动作向量顺序（`bio22` / `shadow22`）

- `[0..4]` 腕部：`wrist_x`（相对位移）、`wrist_y`、`wrist_z`、`wrist_roll`、`wrist_pitch`
- `[5..9]` 拇指：`th_cmc_abd`、`th_cmc_flex`、`th_mcp_abd`、`th_mcp_flex`、`th_ip`
- `[10..12]` 食指、`[13..15]` 中指、`[16..18]` 无名指、`[19..21]` 小指：各含 `mcp_abd`、`mcp_flex`、`pip`

---

## 3. 模型骨干变体（`--arch`）

`PianoINTACTZero88` 共享同一套世界模型接口（`z_t ∈ ℝ^128`、`pred_horizon=8`、物理探针、SADL、Hindsight 与可微想象），通过 `--arch` 选择三种骨干：

| `--arch` | `arch` 标签 | 编码器 $E_\theta$ / 意图编码器 $G_\omega$ | 意图-动作头 $I_\eta$ | 参数量 | 想象约束差异 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `mlp` | `piano_intact_zero_88` | 残差 MLP (`StateEncoder` / `ScoreIntentEncoder88`) | 稠密共享 MLP (`IsomorphicIntentToAction`) | `1.19M` | 基础想象损失 |
| `token` | `piano_intact_zero_88_token` | `TokenStateEncoder88` + `TokenScoreIntentEncoder88`（`d_tok=64, 4 heads`） | 稠密共享 MLP | `0.89M` | 基础想象损失 |
| `token_v2` | `piano_intact_zero_88_token_v2` | `TokenStateEncoder88` + `TokenScoreIntentEncoder88` | `PartIsolatedIntentToAction88`（6 个隔离输出头：腕5 / 拇5 / 四指各3） | `1.01M` | 额外接入 `tip_x_probe` 防撞间距约束（`≥15mm`）与外展阻尼 |

---

## 4. 训练流程（两阶段并行 Dyna）

1. **阶段 1：自监督探索**
   - 并行采集随机动作轨迹，初始化 `RunningMeanStd`；
   - 联合优化 **SADL 防坍缩**（[losses.py](../jepa_performer/jepa/losses.py)）、**Roll-JEPA 多步预测（`H=8`）**、**物理探针** 与 **单步逆动力学 $I_\eta$**（目标增量为 $\Delta z_{\text{phys}} = \operatorname{sg}(\bar{E}(s_{t+1}) - \bar{E}(s_t))$）。
2. **阶段 2：并行 Dyna 循环（默认 16 轮 × 8 进程）**
   - **在线采样**：在程序化 12 调课程中执行带探索噪声的闭环演奏；
   - **世界模型校准**：混合探索池与近期轨迹微调 $E_\theta, F_\psi, P_\phi, \text{Probes}, I_\eta$ 并 EMA 更新 $\bar{E}$；
   - **Hindsight 意图对齐（先于想象）**：从实际触发音符反推事后乐谱，以 `0.5 * loss_act + 0.8 * loss_intent` 锚定 $G_\omega$；
   - **可微潜空间想象（后于 Hindsight）**：冻结世界模型与 $I_\eta$，从 $z_0$ 滚动 `H=8` 步（`160 ms`），结合 `onset_lead_steps` 预下压掩码、腕部积分位移 `cum_wx`、平滑/Jerk 正则（`token_v2` 下外加防撞间距与外展阻尼）反向优化 $G_\omega$。

---

## 5. 统一评测体系（[benchmark.py](../jepa_performer/jepa/benchmark.py)）

通过 `@register_suite` 注册，支持 `--suites` 按需运行与 `--compare` 横向输出表格：

- **`eval`**：14 首评测曲 × 5 次 `±15 mm` 初始手腕扰动，报告 `Frame F1`、`Onset F1 @50ms`、`Note+Offset F1`、`Hold Complete / Uninterrupted Hold`、误触分解（`retrigger` / `timing` / `neighbor` / `release_tail` / `other`）与推理延迟。
- **`diag`**：执行器时延、想象与真实 rollout 偏差、局部坐标系失配、逆动力学 `R²` 与意图分布偏移。
- **`biomech`**：7 首代表曲上的 `min_tip_sep (mean/p05 mm)`、`overlap < 12mm`、`crossing`、`idle_finger_vel` 与 `abd_rms`。

### 当前三种骨干实测对照（`benchmark.py --compare e3 e4a e4b`）

| 指标 | `mlp` (`e3`, `1.19M`) | `token` (`e4a`, `0.89M`) | `token_v2` (`e4b`, `1.01M`) |
| :--- | :---: | :---: | :---: |
| All 14 `Frame F1` (±15mm) | `0.8380 ± 0.0102` | `0.8323 ± 0.0100` | `0.8177 ± 0.0335`（标称 `0.8447`） |
| All 14 `Onset F1 @50ms` | `0.7090` | `0.7259` | `0.7360` |
| All 14 `Note+Offset F1` | `0.6670` | `0.6879` | `0.7085` |
| `Uninterrupted Hold` | `93.8%` | `94.3%` | `97.3%` |
| `Wrist mm/note` | `10.21` | `8.81` | `7.17` |
| 误触总数（`neighbor` / `retrigger`） | `298.4` (`159.8` / `34.4`) | `214.4` (`102.4` / `34.0`) | `170.0` (`84.8` / `17.4`) |
| `min_tip_sep` (均值 / p05 mm) | `10.1 / -10.0` | `8.0 / -3.5` | `19.1 / +3.9` |
| `overlap < 12mm` / `crossing` | `44.6%` / `16.3%` | `70.5%` / `13.1%` | `9.7%` / `0.1%` |
| `idle_vel` / `abd_rms` | `0.917` / `0.477` | `0.812` / `0.489` | `0.600` / `0.267` |

**当前已知现象**：`token_v2` 的分指隔离动作头与防撞间距约束显著改善了固定手位下的独立性与指间形态（交叉率 `0.13%`、总误触 `-43%`），但手腕整体移动明显不足（实测 `hanon_01` / `zs_triads_c` / `zs_chords_d` 的 `wx_span` 仅 `17–32 mm`），导致在 `±15 mm` 初始偏移和跨把位乐句上出现明显方差与漏音。后续将围绕整体架构重新设计解决。
