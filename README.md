# JEPAPerformer

以**具身灵巧手世界模型**为核心的 MuJoCo 88 键音乐会钢琴动作执行研究项目。系统将**演奏意图规划（Tier 1）**与**具身动作实施（Tier 2）**解耦，当前聚焦 Tier 2：让 22-DoF 灵巧手在不绑定固定曲目的前提下，具备物理理解力、自身运动学理解力与连续动作衔接能力。

- 工程铁律与工作流：[AGENTS.md](AGENTS.md)
- 当前活跃周报：[docs/weekly/2027-W01.md](docs/weekly/2027-W01.md)

## 实现方法

1. **双层解耦契约（Tier 1 → Tier 2）**：演奏意图层仅输出连续物理事件流 `KeyStrokeCommand`（目标键位、击键力度、起音时间、保持时值），经 `encode_goal_horizon()` 投影至手心平移等变坐标系下的固定前瞻窗口 `GoalHorizon (8, 7)`，完全不依赖固定曲目或静态乐谱。
2. **88 键物理仿真与本体观测（`src/env/`）**：在完整 88 键音乐会钢琴与 `bio22` 22-DoF 仿生右手（腕部 5-DoF + 拇指 5-DoF + 四指 12-DoF）中，实时输出 `166D` 平移等变 Markov 状态（关节/指尖位姿与接触力 + 手腕中心局部 15 键键深、键角速度与黑白键几何），并以琴键越过触发深度时的峰值角速度标定连续物理力度。
3. **Stage A — 无乐谱实体解耦世界模型（`src/world_model/`）**：通过纯随机与结构化物理探索采集交互轨迹，构建 `FactorizedTokenJEPA`，将隐状态显式拆分为自身本体（`wrist + 5 shared fingers`）与局部乐器接触场（`15 local keys`）共 21 个实体 Token；联合多步开环 Roll-JEPA、`SADL` 防坍缩与物理探针（键深、击键速度、指尖 3D 位姿、接触力）学习物理与自身动力学。
4. **Stage B — 潜空间想象与分指执行控制（`src/controller/`）**：在世界模型之上构建 `GoalConditionedTokenController`（6D 指尖-目标几何交叉注意力 + 逐肢体 GRU 时序记忆 + 5 指完全独立动作头），在程序化键盘原语（力度梯度、宽时值、和弦复调、大跳换把、随机混合）上通过 Dyna 闭环交互、可微多步潜空间想象、真实物理 Hindsight 锚定与防误触屏障进行端到端优化，并在只读 `eval/` 套件与 3D 实时工作台上验收。

## 仓库路由

```text
JEPAPerformer/
├── AGENTS.md                 # 工程规范、零魔法数字红线与交付自检
├── configs/                  # 唯一参数配置源（env / data / world_model / controller / eval / workbench）
├── src/
│   ├── contracts/            # Tier 1 / Tier 2 解耦契约（GoalHorizon / HeardSound）
│   ├── env/                  # 88 键 MuJoCo 钢琴 + bio22 22-DoF 灵巧手仿真
│   ├── listening/            # 三原则真实物理听觉回报函数（R_sound / F_reach / R_bio）
│   ├── data/                 # 无乐谱物理探索采样器 & 键盘动作原语生成器
│   ├── world_model/          # Stage A 具身 JEPA 世界模型（MLP / 实体解耦 Token）
│   ├── controller/           # Stage B Goal-Conditioned 分指控制器、Critic 与 Latent MPC
│   └── workbench/            # FastAPI + WebSocket 3D 实时随机原语推理工作台服务端
├── eval/                     # 只读泛化评测套件（world_model_eval / primitive_eval）
├── tests/                    # 契约、物理回归、世界模型、控制器与工作台单元测试
├── web/                      # Three.js 3D 可视化前端
└── docs/weekly/              # 活跃周报与 archive/ 历史周报归档
```

## 常用命令（Windows PowerShell 5.1）

```powershell
# 运行单元测试与物理回归测试
.\.venv\Scripts\pytest.exe -v tests/

# 采集 Stage A 无乐谱物理探索数据
.\.venv\Scripts\python.exe -m src.data.exploration --config configs/data/explore_base.yaml

# 训练并自动在只读 eval/world_model_eval.py 上评测世界模型
.\.venv\Scripts\python.exe -m src.world_model.train --config configs/world_model/wm_token_v4.yaml

# 训练 Stage B 通用键盘执行控制器（冷启 / 基线精修）
.\.venv\Scripts\python.exe -m src.controller.train --config configs/controller/exec_coldstart.yaml
.\.venv\Scripts\python.exe -m src.controller.train --config configs/controller/exec_baseline.yaml

# 启动 3D 实时随机原语推理工作台（http://127.0.0.1:8000）
.\.venv\Scripts\python.exe -m src.workbench.app --config configs/workbench/default.yaml
```

## 核心接口契约

- **输入（Tier 1 → Tier 2）**：`list[KeyStrokeCommand]`，经 `encode_goal_horizon()` 投影为手心平移等变 `(max_events, 7)` 连续前瞻张量。
- **物理环境（`src/env/`）**：88 键 + `bio22` 22-DoF 仿生右手，`166D` 平移等变 Markov 观测、`22D` 归一化动作，内置击键峰值角速度物理力度传感与 `snapshot()/restore()`。
- **具身世界模型（`src/world_model/`）**：`BaseEmbodiedWorldModel` 统一接口，实体解耦自身本体与局部接触场，支持多步开环推演与物理/本体探针解码。
