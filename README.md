# JEPAPerformer

以**具身灵巧手世界模型**为核心的 MuJoCo 88 键音乐会钢琴动作执行研究项目。系统将**演奏意图规划（Tier 1）**与**具身动作实施（Tier 2）**解耦，当前聚焦 Tier 2：让 22-DoF 灵巧手在不绑定固定曲目的前提下，具备物理理解力、自身运动学理解力与连续动作衔接能力。

- 工程铁律与工作流：[AGENTS.md](AGENTS.md)
- 当前活跃主线：[docs/2026-12-30-listening-first.md](docs/2026-12-30-listening-first.md)

## 实现方法

1. **双层解耦契约（Tier 1 → Tier 2）**：演奏意图层仅输出连续物理事件流 `KeyStrokeCommand`（目标键位、击键力度、起音时间、保持时值），经 `encode_goal_horizon()` 投影至手心平移等变坐标系下的固定前瞻窗口 `GoalHorizon (8, 7)`，完全不依赖固定曲目或静态乐谱。
2. **88 键物理仿真与本体观测（`src/env/`）**：在完整 88 键音乐会钢琴与 `bio22` 22-DoF 仿生右手（腕部 5-DoF + 拇指 5-DoF + 四指 12-DoF）中，实时输出 `166D` 平移等变 Markov 状态（关节/指尖位姿与接触力 + 手腕中心局部 15 键键深、键角速度与黑白键几何），并以琴键越过触发深度时的峰值角速度标定连续物理力度。
3. **Stage A — 高精度物理感知世界模型（`src/world_model/`）**：通过无乐谱物理探索采集交互轨迹，构建 `FactorizedTokenJEPA`，将隐状态显式拆分为自身本体（`wrist + 5 shared fingers`）与局部乐器接触场（`15 local keys`）共 21 个实体 Token；联合多步开环 Roll-JEPA、`SADL` 防坍缩、指尖-琴键几何注意力偏置与物理探针学习高精度接触与运动学动力学。
4. **Stage B + Stage C — 听觉核心双引擎闭环控制（`src/controller/` & `src/listening/`）**：在世界模型之上构建 `GoalConditionedTokenController`（听觉目标流 `GoalSound` × 真实物理听觉流 `HeardSound` 双交叉注意力 + 逐肢体 GRU + 5 指独立动作头）。Stage B 借助可微世界模型在真实古典教材曲库（哈农/拜厄/音阶琶音/车尔尼）上破冰，Stage C 在真实 MuJoCo 物理中以 4 原则事件级听觉回报与非对称特权 Critic 开展 PPO 闭环精修，并在只读 `eval/` 与 3D 实时工作台上验收。

## 仓库路由

```text
JEPAPerformer/
├── AGENTS.md                 # 工程规范、零魔法数字红线与交付自检
├── configs/                  # 唯一参数配置源（env / data / listening / world_model / controller / eval / workbench）
├── src/
│   ├── contracts/            # Tier 1 / Tier 2 解耦契约（GoalHorizon / HeardSound）
│   ├── env/                  # 88 键 MuJoCo 钢琴 + bio22 22-DoF 灵巧手仿真
│   ├── listening/            # 事件级听觉状态机、真实物理发声追踪与听觉回报函数
│   ├── data/                 # 无乐谱物理探索、原语生成器与双声部古典钢琴曲库采样
│   ├── world_model/          # Stage A 具身 JEPA 世界模型（实体解耦 Token + 几何偏置）
│   ├── controller/           # Stage B Dyna 控制器、Stage C 实物理 PPO 与 Latent MPC
│   └── workbench/            # FastAPI + WebSocket 3D 实时曲目与原语推理工作台服务端
├── eval/                     # 只读泛化评测套件（world_model_eval / primitive_eval / song_eval）
├── tests/                    # 契约、物理回归、听觉、世界模型、控制器与工作台单元测试
├── web/                      # Three.js 3D 可视化前端
└── docs/                     # 活跃主线文档（YYYY-MM-DD-mainline.md）与 archive/ 归档
```

## 常用命令（Windows PowerShell 5.1）

```powershell
# 运行单元测试与物理回归测试
.\.venv\Scripts\pytest.exe -v tests/

# 采集 Stage A 无乐谱物理探索数据
.\.venv\Scripts\python.exe -m src.data.exploration --config configs/data/explore_base.yaml

# 训练并自动在只读 eval/world_model_eval.py 上评测世界模型
.\.venv\Scripts\python.exe -m src.world_model.train --config configs/world_model/wm_token_precision_v2.yaml

# 训练 Stage B Dyna 控制器与 Stage C 实物理听觉 PPO
.\.venv\Scripts\python.exe -m src.controller.train --config configs/controller/exec_w01_ctrl10_wm03_final.yaml
.\.venv\Scripts\python.exe -m src.controller.ppo --config configs/controller/ppo_w01_ppo07_wm03_frozen.yaml

# 启动 3D 实时演奏推理工作台（http://127.0.0.1:8000）
.\.venv\Scripts\python.exe -m src.workbench.app --config configs/workbench/default.yaml
```

## 核心接口契约

- **输入（Tier 1 → Tier 2）**：`list[KeyStrokeCommand]`，经 `encode_goal_horizon()` 投影为手心平移等变 `(max_events, 7)` 连续前瞻张量。
- **物理环境（`src/env/`）**：88 键 + `bio22` 22-DoF 仿生右手，`166D` 平移等变 Markov 观测、`22D` 归一化动作，内置击键峰值角速度物理力度传感与 `snapshot()/restore()`。
- **具身世界模型（`src/world_model/`）**：`BaseEmbodiedWorldModel` 统一接口，实体解耦自身本体与局部接触场，支持多步开环推演与物理/本体探针解码。
