# Piano-JEPA 瓶颈分析与改进路线（Research Note）

> **范围**：当前主线 `INTACT-Zero v4`（[intact_zero_88.py](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/intact_zero_88.py)，`bio22` 22-DoF 手 + 88 键钢琴）。
> **依据**：代码审阅 + 现有产物 [eval_report_88key.json](file:///d:/Cherry/JEPAPerformer/checkpoints/eval_report_88key.json)、[training_history_88key.json](file:///d:/Cherry/JEPAPerformer/checkpoints/training_history_88key.json)。
> **结论性质**：文中带“假设”标记的结论需要用第 5 节的诊断实验验证；其余结论可直接从代码/日志读出。

---

## 0. TL;DR

当前系统“能弹”，但细节差。问题主要**不在 JEPA 表征本身**（erank 稳定在 43→46，没有坍缩；`wm_probe≈0.0045`），而在**表征 → 动作**和**想象 → 现实**这两段链路上。按影响大小排序，五个主要瓶颈：

| # | 瓶颈 | 一句话 | 直接症状 |
|:-:|:--|:--|:--|
| B1 | **想象中的坐标系不一致** | 想象训练里的乐谱条件和目标掩码都按**真实**轨迹的手腕位置算，不跟随**想象中**的手腕位置 | 黑键、换把、大跨度表现差；`imag_hit` 越训越高 |
| B2 | **INTACT 动作头冻结，意图可以跑出流形** | 想象阶段只训练 `G_ω`；`I_η` 冻结，只在 babbling 数据上学过 1 步逆动力学；没有 `L_intent` 约束 `Δz_goal` | 策略表达能力受限于 1 步逆模型；和弦/多指同时下键召回率低 |
| B3 | **一阶想象视野太短、没有价值函数、容易利用模型误差** | H=8（160 ms）BPTT 穿过确定性 GRU，没有 critic，没有不确定性惩罚 | 第 2→12 轮真实 F1 停在 ~0.5，想象损失却持续变化 |
| B4 | **观测/乐谱表示不适合精细接触** | 离散 `argmin` 窗口 + 按半音索引（不是按空间位置）；缺上一帧控制目标和琴键速度 | 跨音窗时跳变；黑键 recall 0.40–0.55；重复触发 |
| B5 | **训练闭环里没有任何真实奖励信号** | 真实 rollout 只拿来训练世界模型，从不直接优化真实 F1，也不做自模仿 | 训练和评测之间存在系统性落差 |

**投入产出比最高的三项改动**（第 4 节 P0）：

1. **Hindsight 自模仿（GCSL 式）**：任何真实轨迹都可以看作“它实际弹出的那份乐谱”的专家示范。这样可以零专家地补上真实监督（解决 B2、B5）。
2. **想象坐标系一致化**：目标改在锚定坐标系下表达，乐谱特征改成可微、随想象中的手腕重新计算（解决 B1）。
3. **价值函数 + 模型集成不确定性惩罚**：用 PWM/SHAC 式的有限视野加 bootstrap 替代裸 H=8（解决 B3）。

---

## 1. 现状快照

### 1.1 当前管线

```mermaid
flowchart LR
    subgraph P1["Phase 1 · 自监督 (babbling 128 ep × 240 步 ≈ 30k 帧)"]
        O["obs 94D"] --> E["StateEncoder MLP"] --> Z["z 128D"]
        Z --> PR["GRU Predictor H=8"]
        Z --> PB["Probes: 15键深度 / 腕速 / 指尖x"]
        Z --> INV["I_η 逆动力学 (z, z'_EMA − z) → a"]
    end
    subgraph P2["Phase 2 · Dyna 12 轮 × 40 ep"]
        RO["8 进程 MuJoCo rollout (G+I 策略 + 噪声)"] --> WMA["WM 适配 4 epoch"]
        RO --> IMG["想象训练 10 epoch<br/>只训 G_ω，冻结 E/Pred/Probe/I_η"]
    end
    P1 --> P2
```

### 1.2 评测结果（当前 checkpoint，1.18M 参数，CPU 0.75 ms）

| 类别 | 曲目 | F1 | Precision | Recall | 命中/总数 | 额外 onset | 时延 ms |
|:--|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| 训练风格 | hanon_01 / 02 / 05 | 0.86 / 0.78 / 0.88 | ~0.92 | 0.68–0.84 | 54–63/65 | 20–23 | 15–18 |
| 训练风格 | **hanon_08（三度）** | **0.56** | **0.46** | 0.72 | 54/65 | 39 | 25 |
| 零样本 | hanon_17 / 18 | 0.93 / 0.94 | 0.95 | 0.92 | **65/65** | **15** | 13 |
| 零样本 | **hanon_16（六度扩指）** | **0.49** | **0.38** | 0.70 | 46/65 | **61** | 28 |
| 零样本 P2 | hanon_16_F# / 18_Eb（黑键） | 0.52 / 0.66 | 0.76–0.82 | **0.40–0.55** | 40–44/65 | 41–51 | 21–28 |
| 零样本 P2 | 三和弦 / D 大调和弦 | 0.68 / 0.57 | 0.84–0.94 | **0.44–0.54** | 18–25/~33 | 30–41 | 26–28 |

汇总：mean F1 **0.737**；零样本 Hanon **0.809**；零样本 P2（黑键/和弦）**0.639**。

### 1.3 从数据里能直接读出的四种失败模式

1. **重复触发（re-trigger）**：hanon_17/18 已经 65/65 全部命中、frame precision 0.95，但仍有 15 个额外 onset。说明在保持音的过程中，琴键深度跨过了 `NOTE_OFF_DEPTH=0.34 → NOTE_ON_DEPTH=0.56` 的迟滞带（[env.py:45-46](file:///d:/Cherry/JEPAPerformer/jepa_performer/instruments/piano_88key/env.py#L45-L46)），属于**保持稳定性**问题。`hit_dur_coverage` 只有 0.85–0.94，也印证了这一点。
2. **大跨度/三度误触（precision 崩溃）**：hanon_16（0→5 六度）和 hanon_08（三度）的 precision 只有 0.38–0.46。扩指时碰到了邻键。
3. **黑键与和弦漏音（recall 崩溃）**：P2 类曲目 precision 尚可，但 recall 只有 0.40–0.55。多指同时下键、前伸到黑键的动作没学会。
4. **时序误差 13–35 ms**：相当于 0.6–1.7 个控制步（50 Hz）。错误越多的曲目时延越大，说明时序误差和动作质量是耦合的。

### 1.4 训练曲线

| 轮次 | 1 | 2 | 5 | 8 | 12 |
|:--|:-:|:-:|:-:|:-:|:-:|
| rollout F1 | 0.001 | 0.468 | 0.577 | 0.558 | 0.530 |
| `imag_hit` | 0.058 | 0.094 | 0.145 | 0.197 | 0.206 |
| `wm_pred` | 0.089 | 0.095 | 0.095 | 0.094 | 0.091 |
| erank | 43.4 | 43.7 | 44.3 | 45.0 | 45.9 |

- **第 2 轮之后真实 F1 基本不再提升**。约 92% 的训练时间（每轮 ~100 s）没有转化成真实性能。
- `imag_hit` 涨了 3.5 倍。一部分来自课程变难（stage_progress 0→1），但它同时说明 **G_ω 在想象目标上也没有收敛**。
- `wm_pred` 和 `inv_loss` 都处于平台期，世界模型在当前数据和容量下已经饱和。
- erank 持续升高，**坍缩不是问题**。SADL 的投入可以减少。

---

## 2. 瓶颈详解

### B1 想象中的坐标系不一致（最隐蔽，影响最大）

[compute_imagination_loss](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/intact_zero_88.py#L619-L692) 从 `z_0` 出发想象 8 步。但它使用的三类条件和目标，全部是在**真实 rollout** 里按**真实手腕位置**算出来的：

| 量 | 计算位置 | 问题 |
|:--|:--|:--|
| `sf_seq[:, h]` 乐谱特征 | [intact_zero_88.py:356](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/intact_zero_88.py#L356)，用真实 `wx`、真实 `tips` | 想象中手腕移到别处时，策略看到的仍是“真实手腕位置下的乐谱”。这是**开环 teacher forcing**，策略学不到“我移动之后乐谱在我眼里怎么变” |
| `tgt_depths` 15 键目标掩码 | [intact_zero_88.py:371](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/intact_zero_88.py#L371)，`center_idx` 由真实 `wx` 决定 | `key_depth_probe(z_pred)` 输出的是**想象中手腕**周围的 15 键。两者索引可能错开 1–2 个半音，等于用错位的标签训练 |
| `tgt_dx` 手腕目标 | [intact_zero_88.py:385](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/intact_zero_88.py#L385)，相对第 `idx+h+1` 步的**真实**手腕 | `cum_wx` 是相对第 `idx` 步的**想象**位移（[L657-659](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/intact_zero_88.py#L657-L659)），参考系不同，目标噪声随 h 增大 |

**后果**：手腕偏离真实轨迹越远，梯度越错。偏离最大的恰好是**换把、黑键前伸、大跨度**这些场景，与 1.3 节的失败模式 2、3 吻合。也能解释为什么真实 F1 停在第 2 轮：只要策略开始偏离生成数据的策略，监督信号就失真。

### B2 INTACT 动作通路的表达瓶颈

1. **`I_η` 在想象阶段被冻结**（[L701-709](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/intact_zero_88.py#L701-L709)），只通过 [逆动力学损失](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/intact_zero_88.py#L597-L599) 训练。数据主要是 babbling 加带噪 rollout，所以策略能输出的动作被限制在“1 步逆模型能解码出的动作”范围内。实际可训练的策略参数只有 `G_ω`（约 0.25M）。
2. **1 步逆动力学在位置伺服下是病态的**。手指执行器是 PD 位置控制（`kp≈2.8, kv≈0.075, forcerange≈1.35`，[hands.py](file:///d:/Cherry/JEPAPerformer/jepa_performer/instruments/piano_88key/hands.py)）。动作要过几步才完全反映到状态上，20 ms 内的 `Δz` 主要由被动动力学和之前的控制目标决定。结果是 `a_t` 和 `Δz_t` 不是一一对应，逆模型只能学到条件平均，下键动作被“平均”得偏软。
3. **`Δz_phys` 跨了两个编码器**：`z_tgt[:,0]` 来自 EMA 目标编码器，`z_0` 来自在线编码器。这个差同时包含“物理变化”和“两个编码器之间的漂移”，`I_η` 学到的意图空间里混进了一个与物理无关的偏置。
4. **没有意图流形约束**。原设计（[JEPA_ARCHITECTURE.md §2.3](file:///d:/Cherry/JEPAPerformer/docs/JEPA_ARCHITECTURE.md)）里的 `L_intent: G ≈ sg(Δz_phys)` 在 v4 中没有实现，只剩 `0.015·‖g‖²`（[L673](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/intact_zero_88.py#L673)）。`G_ω` 可以输出 `I_η` 从未见过的 `Δz`，把 `I_η` 推到分布外，再经过 tanh 饱和就会出现抖动或僵直。
5. **babbling 的动作分布太窄**。同时下键的手指最多 3 根且随机选，并不对准具体琴键；黑键前伸只在 `raw_target[1]` 的四个离散值里随机。`I_η` 很少见到“对准某个键精确下压并保持”的动作，这正是和弦和黑键 recall 低的底层原因之一。

### B3 想象优化：短视、没有价值函数、利用模型误差

- **视野**：H=8 对应 160 ms，而 Hanon 92 BPM 下每个八分音符约 326 ms。想象中**看不到下一个音符之后的后果**，无法学“为下一跳提前移手”“为同音反复提前抬指”。乐谱前瞻虽然延伸到 0.44 s，但前瞻信息只进入了策略输入，**没有进入优化目标**。
- **没有 critic**：截断处没有 bootstrap，目标是纯短期的。
- **确定性 GRU，没有不确定性估计**：接触动力学是不连续、多模态的（下键/未下键）。确定性预测器在接触边界附近会给出“平均”的 `z`，probe 读出的中间深度（如 0.6）在真实里可能根本不会发生。策略梯度会把动作推向这些模型误差区域（**model exploitation**，即利用模型误差）。【假设，用第 5 节 D1 验证】
- **目标函数里藏着一个规划器**：`loss_wx` 让手腕质心跟随**活跃音符质心**，`loss_wy` 用 `has_black → 0.78 / −0.32` 的硬规则。
  - 对单音跑动来说，这等于“手腕追着每个音走”，和“把位保持、五指分工”冲突。
  - 对黑白混合和弦，`wy` 被强制成黑键前伸，导致白键手指位置不对。
  - 这与 Route A 16-DoF PPO 版本“靠能量最小化涌现把位”的理念相反，而那个版本的零样本 Hanon F1 是 0.84，高于当前的 0.81。
- **目标没有考虑物理时延**：`tgt_depths` 在音符开始的那一帧就要求深度 ≥ 0.9，但琴键从开始下压到触发 note-on 需要若干个物理步。损失会把动作推向“整体提前”，同时又惩罚提前的误触，两者互相拉扯，结果是时延误差居高不下。
- **损失项太多**：9 项手调权重（6.0/9.0/2.8/1.3/0.9/0.3/1.2/1.5/0.015），相互耦合，难以诊断。

### B4 观测与乐谱表示

1. **离散窗口混叠**：[env.py:317](file:///d:/Cherry/JEPAPerformer/jepa_performer/instruments/piano_88key/env.py#L317) 和 [hanon.py:149](file:///d:/Cherry/JEPAPerformer/jepa_performer/instruments/piano_88key/hanon.py#L149) 都用 `argmin` 选中心键。手腕跨过两键中点时，15 个槽位整体平移一格，输入发生阶跃，在换把时引起动作跳变。
2. **按半音索引，而不是按空间位置**：钢琴键在 x 方向上不是等距分布的，黑键夹在白键之间，而且黑白键的排列随音级周期为 12 变化。按半音排列的 15 维向量与指尖的空间位置之间是一个**与调性相关**的映射，网络必须针对 12 种中心键分别学会。这是**移调后（F#、Eb）性能大幅下降**的结构性原因。指尖对齐特征（`under / nearest dx / is_black`）缓解了一部分，但“最近目标”可以被多根手指同时选中，没有做分配。
3. **非马尔可夫**：
   - 观测里**没有上一帧的控制目标**。对位置伺服来说，当前 ctrl 目标本身就是状态的一部分。
   - **没有琴键角速度**，而它决定是否即将触发或释放，以及力度。
   - 只用单帧，没有历史。
   这三点叠加，策略很难稳定**保持**琴键，直接对应失败模式 1。
4. **控制频率 50 Hz**：时序分辨率 20 ms，与当前 13–35 ms 的时延误差处在同一量级。事件检测是 2 ms 子步级的，但决策只能 20 ms 一次。

### B5 训练闭环与数据

- 真实交互总量约为 30k（babbling）+ 12 × 40 ep ≈ **20 万帧**量级，对 22-DoF 接触任务偏少。
- **真实奖励从未被优化**。rollout 只用来更新世界模型（以及 `obs_mean/std` 固定不变），策略始终只在想象里被训练。只要想象有偏差，偏差就会一直保留。
- 想象数据集只用最近 3 轮，而且每轮 10 epoch、lr 1e-3，`G_ω` 容易过拟合当前轮的状态分布。
- 课程 BPM 范围为 74–100，评测 Hanon 92 BPM 在范围内；但 block chords 采样权重最高只有 0.30，和弦样本不足。

### 次要问题（非瓶颈）

- **SADL**：erank 稳定、`wm_probe` 很低，**不需要再投入**。后续可以考虑用 LeJEPA 的 SIGReg（推向各向同性高斯）同时替代 SADL 和 EMA，以简化超参，但不会带来性能跃升。
- **参数量**：1.18M 不是瓶颈。瓶颈在结构和监督信号，不在规模。

---

## 3. 根因关系图

```mermaid
flowchart TD
    R1["半音索引 + argmin 窗口"] --> S1["黑键/移调泛化差"]
    R2["想象中条件/目标用真实坐标系"] --> S2["换把/跨度梯度错误"]
    R3["I_η 冻结 + 1 步逆模型病态"] --> S3["动作偏软、和弦漏音"]
    R4["无 L_intent，意图离开流形"] --> S3
    R5["H=8 无 critic + 确定性 WM"] --> S4["模型利用、真实 F1 平台"]
    R6["无上一帧 ctrl / 键速"] --> S5["保持不稳、重复触发"]
    R7["目标无时延补偿 + 隐式规划器"] --> S6["时延误差、把位冲突"]
    R8["无真实奖励 / 无自模仿"] --> S4
    S1 --> F["细节不足：误触 + 漏音 + 重复触发 + 时延"]
    S2 --> F
    S3 --> F
    S4 --> F
    S5 --> F
    S6 --> F
```

---

## 4. 改进方案（按投入产出比排序）

### P0：1–3 天可完成，预期收益最大

#### P0-1 Hindsight 自模仿（HER / GCSL 式），零专家地引入真实监督

**核心观察**：策略是**以乐谱为条件**的。任何一段真实 rollout，无论弹得好坏，都是“它**实际弹出的那份乐谱**”的完美示范。

做法：

1. 对每条真实 rollout，用 `note_events`（含时间、MIDI、力度）和 `note_off` 重建 **hindsight 乐谱** `Piece88_hs`。
2. 用与评测完全相同的函数 `get_egocentric_score_features(t, bpm, wx_real, tips_real)` 计算 hindsight 乐谱特征 `sf_hs`。此时坐标系天然一致。
3. 监督损失：`L_hs = SmoothL1( tanh(I(z_t, G(z_t, sf_hs_t))), a_t )`，对 `G` 和 `I` 同时训练。
4. 再把原乐谱下“弹对了”的片段（当前窗口命中、没有误触）加权进来，相当于 filtered BC / self-imitation。
5. 迭代：采集 → hindsight 重标 → BC → 采集，就是 GCSL 的循环。动作噪声本身就是探索来源。

```python
def hindsight_piece(note_events, bpm, t0=0.0) -> Piece88:
    on = {}
    notes = []
    for ev in note_events:                       # 按时间排序
        if ev.type == "note_on":
            on[ev.midi] = ev
        elif ev.type == "note_off" and ev.midi in on:
            s = on.pop(ev.midi)
            notes.append(ScoreNote88(midi=ev.midi,
                                     start_beat=s.time * bpm / 60,
                                     duration_beats=(ev.time - s.time) * bpm / 60,
                                     velocity=s.velocity))
    return Piece88(id="hs", title="hindsight", subtitle="", default_bpm=bpm,
                   lead_in_beats=1.0, notes=notes)
```

**为什么有效**：它绕开了 B1、B2、B3。监督来自真实物理，没有想象误差；动作头 `I_η` 也被真实成功数据训练。它的“零专家”属性与项目理念完全一致。
**预期**：和弦、黑键 recall 明显上升，重复触发减少。只要 rollout 里出现过某个技巧，它就能被保留下来。

#### P0-2 想象坐标系一致化（修复 B1）

1. **锚定坐标系的目标**。在一段 H 步想象内固定锚点 `c0 = center_idx(wx_0)`。新增 `anchored_depth_probe(z_h, Δx_h)`，输出 `c0−14 … c0+14` 共 29 个键的深度，其中 `Δx_h` 是想象中的手腕累计位移。它可以用指令累计 `Σ a[...,0]*0.022` 近似（这是指令值，实际位置会因 PD 跟踪存在滞后），更准确的做法是新增一个 `wrist_dx_probe`，从 `ẑ_h` 读出相对锚点的实际位移。
   - WM 训练时，监督标签取真实 88 键深度在锚定窗口里的切片。因此 rollout 需要额外存 `key_depths_88`，目前只存了局部 15 键。
   - 想象目标同样在锚定窗口中表达。
2. **可微乐谱特征**。把 `get_egocentric_score_features` 改写成 torch 版本：输入绝对 88 键 piano roll（与状态无关，可以预先计算）和想象中的 `wx_h`、`tip_x_h`（来自 `tip_x_probe`），所有 `argmin`/最近邻改成高斯核软化。这样 `sf_h` 随想象状态闭环变化，梯度也能流过“移动手 → 乐谱相对位置变化”这条路径。
3. 去掉 `tgt_dx` 和 `loss_wx`。手腕该去哪里，由“键被按下”这一结果反推，不再预先规定（见 P0-4）。

#### P0-3 观测补全（修复 B4.3，针对重复触发）

| 新增 | 维度 | 理由 |
|:--|:-:|:--|
| 上一帧归一化动作 `a_{t-1}` | 22 | 位置伺服下 ctrl 目标是状态的一部分，补上后系统才是马尔可夫的 |
| 局部 15 键角速度 | 15 | 判断键是否在下降或回弹，用于稳定保持、控制力度 |
| 指尖 z 速度 | 5 | 下键/抬指的相位 |
| 窗口连续偏移 `frac = (wx − x_center)/WHITE_PITCH` | 已有 | 保留，配合 P1-1 的空间化表示彻底解决混叠 |

改动只涉及 [env.py `_get_obs`](file:///d:/Cherry/JEPAPerformer/jepa_performer/instruments/piano_88key/env.py#L306) 和 `hands.py` 里的切片常量，需要重新做 Phase 1 预训练（约 2 分钟）。

#### P0-4 精简想象目标：去掉隐式规划器，加入时延补偿

用**三类事件化目标**替代 9 项手调损失：

$$
\mathcal{L} = \underbrace{\sum_{k\in\text{onset}} \big(1-\hat d_{k,\,t_k+\delta}\big)_+^2}_{\text{按时触发}}
+ \underbrace{\sum_{k\in\text{hold}} \big(0.62-\hat d_{k}\big)_+^2}_{\text{保持在迟滞带上方}}
+ \underbrace{\sum_{k\notin\text{target}} \text{Huber}(\hat d_k)}_{\text{误触/按时释放}}
+ \lambda_{\text{assign}}\,\text{Sinkhorn}(\text{tips},\text{targets})
+ \lambda_{e}\,\text{Energy}
$$

- **保持阈值设为 0.62**，略高于 `NOTE_ON_DEPTH`，并显式要求保持期间深度不低于 0.34，直接针对重复触发。
- **`δ` 时延补偿**：先用阶跃响应测出执行器从指令到 note-on 的时延（见 D3），把 onset 目标沿时间轴移位，不再要求“音符开始那一帧深度就到 0.9”。
- **Sinkhorn 软分配**：在指尖（`tip_x/tip_y` probe）和活跃目标键之间做最优传输，替代 `loss_wx`/`loss_wy`，把“哪根手指去哪个键”留给优化本身决定。思路与 RP1M 用最优传输做自动指法一致。

#### P0-5 修正 INTACT 动作通路（修复 B2）

- `Δz_phys` 统一用目标编码器：`Δz = sg(Ē(s_{t+k}) − Ē(s_t))`。
- **多步意图** `k = 3–4`（60–80 ms），覆盖执行器时延，让逆动力学变得良态；`I_η` 相应输出 k 步动作块，见 P1-2。
- 恢复 `L_intent`：在 P0-1 的 hindsight 数据上做 `G(z, sf_hs) ≈ sg(Δz_phys)`。这是乐谱意图与物理意图之间“有真值”的对齐。
- 想象阶段**解冻 `I_η`**，但加信赖域约束 `β·‖I(z,Δz) − I_frozen(z,Δz)‖²`，防止它偏离逆动力学语义。

---

### P1：1–2 周的结构升级

#### P1-1 结构化 Token 架构：手指 × 琴键 × 音符的交叉注意力

用一个小 Transformer 替代 “94D MLP + 218D 乐谱 MLP”，参数仍可控制在 ~1M：

```mermaid
flowchart LR
    FT["5 个手指 token<br/>(q, qd, tip xyz, force, a_prev)"] --> X["2 层 Transformer d=64<br/>自注意力 + 交叉注意力"]
    KT["~20 个琴键 token<br/>(Δx 连续, is_black, depth, vel, pressed)"] --> X
    NT["前瞻音符 token<br/>(Δt, Δx, is_black, vel, dur)"] --> X
    W["手腕 token"] --> X
    X --> ZL["z (各手指 token 汇聚 + 全局)"]
    X --> ACT["逐指动作头 (权重共享)"]
```

- 琴键和音符用**连续空间坐标 `Δx`** 表示，与半音索引无关。黑键靠几何关系自然区分，移调等变性**由结构保证**，不需要从数据里学（修复 B4.1、B4.2）。
- 和弦是一个**集合**，注意力天然支持多目标分配。
- 逐指动作头共享权重，并加上手指 ID 嵌入。各手指的技能可以相互迁移，有利于无名指、小指这类数据少的手指。
- CPU 延迟预估仍在 ~1–2 ms，远低于 20 ms 预算。

#### P1-2 时序建模与动作分块

- 策略输入加 4 帧历史，或换成轻量 GRU 信念状态。
- **动作分块**（ACT 式）：每步输出未来 `K=4` 步动作，执行时做时间集成（temporal ensembling）。这能显著减少抖动，并与 P0-5 的多步意图对齐。

#### P1-3 世界模型升级

| 改动 | 目的 |
|:--|:--|
| **K=5 个预测头的集成**（共享编码器，每头约 0.1M） | 不确定性估计；想象目标中加 `λ·std(ẑ)` 惩罚（MOPO 思路），抑制模型利用 |
| **事件加权的深度损失**（onset/release 帧加权 5–10 倍，或用 focal） | 接触事件稀疏，均匀 MSE 会把它们淹没 |
| 预测器输入加入 `a_{t-1}` / ctrl 目标 | 与 P0-3 一致 |
| 可选：离散接触状态头（每键 pressed 的 Bernoulli） | 显式建模多模态接触，避免“平均深度” |
| 可选：控制频率改为 100 Hz | 时序分辨率翻倍；仿真开销不变（物理步长仍为 2 ms） |

#### P1-4 价值函数 + λ-return（PWM / SHAC / Dreamer 式）

- 训练 critic `V(z, sf)`，标签来自想象回报和真实回报的混合，奖励直接复用 [train_rl_88.py](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/train_rl_88.py) 里已经验证有效的奖励（命中、误触、onset、能量）。
- 想象目标改为 `Σ_{h<H} γ^h r̂_h + γ^H V(ẑ_H)`，H=8 加上 bootstrap 后，有效视野可达 1–2 s，能学到**提前移手、为同音反复提前抬指**。
- 奖励也可以由一个 `reward head` 从 `z` 学出，用真实奖励监督。这样想象目标与真实评测指标直接对齐，不再依赖手调代理损失。

#### P1-5 测试时 MPPI 精修（TD-MPC2 式）

推理延迟 0.75 ms，而预算是 20 ms，有 **20 倍以上余量**：

- 以 `G+I` 的输出作为提议分布均值，在潜空间里用 MPPI 采样 64–256 条、H=6–8 的动作序列，代价为 `−(r̂ + V)` 加上集成不确定性。
- 只执行第一步，下一步用上次的解做 warm start。
- 预计在 CPU 上为几 ms 量级（需实测），专门修正 onset 时机、和弦同步这类“细节”。

#### P1-6 真实奖励残差 RL 精修

用 `INTACT` 策略作为基座，叠一个残差 PPO：`a = a_base + 0.2·tanh(r_φ)`，加上对基座的 KL 或 L2 正则。它直接在真实 MuJoCo 中优化 F1、onset、保持，属于“最后一公里”的打磨。Route A 已经证明 PPO 在本项目的计算预算内可行（约 10 分钟）。

---

### P2：长期方向

1. **分层：把位/指法作为潜变量**。高层以乐句为单位（约 0.5–2 s）输出把位和指法潜变量，可用最优传输或 Viterbi 软化后作为先验；低层负责执行。可解决远跳和长琶音。
2. **力度与音色控制**：`target_velocity` 目前只是输入，从未被优化。可以加入 note-on 力度误差目标，用于评估“音乐性”细节。
3. **鲁棒性**：对琴键刚度/阻尼、手指 kp/摩擦做域随机化，减少策略对仿真精确参数的依赖，为 `shadow22` 迁移做准备。
4. **大规模并行**：当前 8 进程约 950 步/秒/进程。如果要做 P1-6，可以扩到 16–32 进程，或者评估 MuJoCo MJX/Warp。注意 Intel Arc XPU 上 JAX 支持有限。
5. **JEPA 正则简化**：用 LeJEPA/SIGReg 同时替代 SADL 和 EMA，减少超参。

---

## 5. 先做的诊断实验（验证上述假设，约 1 天）

| ID | 诊断 | 做法 | 判据 |
|:-:|:--|:--|:--|
| **D1** | 想象与现实的差距 | 取真实状态 `s_0`，用 `G+I` 在想象里生成 8 步动作，再把**同一动作序列**开环送入 MuJoCo，逐步比较 `probe(ẑ_h)` 和真实深度 | 若误差随 h 快速增长，并且集中在接触边界或手腕大位移样本上，即证实 B1/B3 |
| **D2** | 额外 onset 分类 | 把 `extra_onsets` 分为：① 同键、在音符时值内重复触发；② 邻键误触；③ 音符结束后的拖尾；④ 其他 | ① 占多数时优先做 P0-3/P0-4；② 占多数时优先做 Sinkhorn 和 P1-1 |
| **D3** | 执行器时延 | 静止手对单键做阶跃指令，测“指令 → note-on”的时间及其随手指/黑白键的分布 | 为 P0-4 的 `δ` 定值；若 > 40 ms，需要提高 kp 或改 100 Hz |
| **D4** | 坐标错位比例 | 统计想象数据集中 `center_idx(wx_real_{h})` 与 `center_idx(wx_imag_{h})` 不一致的比例 | 若超过 10%，B1 是主要瓶颈 |
| **D5** | `I_η` 可解码性 | 在 hindsight 数据上测 `I(z, Δz_phys)` 的动作误差，并对比 k=1 和 k=4 | 若 k=4 明显更好，证实 B2.2 |
| **D6** | 意图分布偏移 | 比较 `G` 输出的 `Δz_goal` 与 `Δz_phys` 的分布（马氏距离 / 最近邻距离） | 若大量样本落在 `Δz_phys` 分布支撑集之外，证实 B2.4 |

---

## 6. 实验路线与消融

| 阶段 | 实验 | 改动 | 主要指标 | 成功标准（参考值） |
|:--|:--|:--|:--|:--|
| 0 | Baseline 复现 | 3 个随机种子 + 评测随机初始手腕扰动 | mean F1 ± std | 先确定噪声水平，单种子结论不可靠 |
| 1 | E1 | P0-3 观测补全 | 额外 onset 数、hit_dur_coverage | 重复触发减少 ≥ 50% |
| 1 | E2 | P0-1 Hindsight 自模仿 | P2 recall | P2 F1 从 0.64 提升到 ≥ 0.75 |
| 1 | E3 | P0-2 坐标一致化 + P0-4 事件化目标 | D1 误差、F1、时延 | 时延 < 15 ms；真实 F1 不再在第 2 轮停滞 |
| 2 | E4 | P0-5 多步意图 + 解冻 `I_η` | 和弦 recall | 三和弦 recall ≥ 0.8 |
| 2 | E5 | P1-1 Token 架构 | F# / Eb 移调 F1 与 C 大调的差距 | 差距 < 0.05 |
| 3 | E6 | P1-3 集成 + P1-4 critic | 真实与想象的回报相关性 | 每轮真实 F1 单调上升 |
| 3 | E7 | P1-5 MPPI | 时延、额外 onset | 时延 < 10 ms |
| 3 | E8 | P1-6 残差 PPO | 全部指标 | mean F1 ≥ 0.92 |

**建议补充的评测指标**（“细节”需要可度量）：

- **Onset F1**（±50 ms 容差，mir_eval 风格），与 frame F1 并列报告。
- **Offset 准确率**与**保持完整率**（每个音符从按下到释放之间没有中断的比例）。
- **重复触发率**（D2 中的 ①）和**邻键误触率**（D2 中的 ②）。
- **力度误差** `|v_played − v_target|`。
- **3 种子 × 随机初始手腕**，报告均值和标准差。

---

## 7. 附录：审阅中发现的工程问题

1. **Route A 脚本与默认手型不兼容**：[train_rl_88.py:255](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/train_rl_88.py#L255) 和 [pretrain_88.py:67](file:///d:/Cherry/JEPAPerformer/jepa_performer/jepa/pretrain_88.py#L67) 调用 `Piano88KeyEnv(control_hz=50.0)` 时，默认手型是 `bio22`（94D/22D），但两个脚本的配置是 77D/16D，`env.step` 会抛出形状错误。需要显式传 `hand_type="legacy16"`，否则 README 里的 Route A 命令无法复现。
2. **文档与代码不同步**：[JEPA_ARCHITECTURE.md](file:///d:/Cherry/JEPAPerformer/docs/JEPA_ARCHITECTURE.md) 引用了 `train.py`、`collect.py`、`eval.py`、`model_25.py`、`piano_25key/`，这些文件在当前仓库中都不存在，链接也是 Linux 路径。§9 报告的是 16-DoF PPO 结果（零样本 Hanon F1 0.84），而当前 checkpoint 是 22-DoF INTACT-Zero（0.81）。建议把两条路线分开报告。
3. **`obs_mean/std` 固定为 babbling 统计量**，没有随 rollout 分布更新。rollout 里接触和下键状态远多于 babbling，部分维度的归一化会偏。
4. **评测是单种子、初始手腕摆放完美的确定性设置**，结果方差未知。见第 6 节的建议。
5. **`PerformanceTracker88` 的 onset 匹配容差为 180 ms**，比较宽松。实际 onset 精度应以 ±50 ms 的 Onset F1 为准。

---

## 8. 参考工作

| 方向 | 工作 | 与本项目的关系 |
|:--|:--|:--|
| 钢琴机器人基准 | **RoboPianist**（Zakka et al., 2023） | Shadow 手 + MuJoCo，key-press F1，指法奖励 |
| 大规模钢琴数据 | **RP1M**（2024/2025） | 用最优传输自动分配指法，flow-matching 模仿学习，对应 P0-4 Sinkhorn 和 P2-1 |
| 潜空间 MBRL | **TD-MPC2**（Hansen et al., 2024） | 无重建潜空间模型 + MPPI + 价值函数，对应 P1-4、P1-5 |
| 一阶世界模型策略优化 | **PWM**（Georgiev et al., 2024）、**SHAC**（Xu et al., 2022） | 一阶梯度 + 有限视野 + critic bootstrap，对应 P1-4 |
| 想象中的 actor-critic | **DreamerV3**（Hafner et al., 2023） | λ-return、不确定性下的鲁棒训练 |
| 动作条件 JEPA | **V-JEPA 2-AC**（Meta, 2025） | 冻结编码器 + 动作条件预测器 + CEM 规划 |
| JEPA 正则 | **LeJEPA / SIGReg**（Balestriero & LeCun, 2025） | 可替代 SADL + EMA |
| 离线模型利用 | **MOPO / MOReL**（2020） | 集成不确定性惩罚，对应 P1-3 |
| 目标重标 | **HER**（2017）、**GCSL**（Ghosh et al., 2019） | 对应 P0-1 Hindsight 自模仿 |
| 动作分块 | **ACT**（Zhao et al., 2023）、**Diffusion Policy**（Chi et al., 2023） | 时间一致性，对应 P1-2 |
