# JEPAPerformer

以**具身灵巧手世界模型**为核心的 MuJoCo 88 键音乐会钢琴动作执行研究项目。系统将**演奏意图规划（Tier 1）**与**具身动作实施（Tier 2）**解耦，当前主线聚焦 Tier 2：让灵巧手在无固定曲目绑定的前提下，具备物理理解力、自身理解力与动作间高效衔接能力。

- 工程铁律与工作流：[AGENTS.md](AGENTS.md)
- 当前活跃周报：[docs/weekly/2026-W53.md](docs/weekly/2026-W53.md)

## 仓库路由

```text
JEPAPerformer/
├── AGENTS.md                 # 工程规范、零魔法数字红线与交付自检
├── configs/                  # 唯一参数配置源（env / data / world_model / eval）
├── src/
│   ├── contracts/            # Tier 1 / Tier 2 解耦契约（MotorCommand / GoalHorizon）
│   ├── env/                  # 88 键 MuJoCo 钢琴 + bio22 22-DoF 灵巧手仿真
│   ├── data/                 # 无乐谱物理探索采样器 & 键盘动作原语生成器
│   ├── world_model/          # Stage A 具身 JEPA 世界模型（MLP / 实体解耦 Token）
│   ├── controller/           # Stage B Goal-Conditioned 分指控制器与 Dyna 潜空间想象
│   └── workbench/            # FastAPI + WebSocket 3D 实时随机原语推理工作台服务端
├── eval/                     # 只读泛化评测套件（world_model_eval / primitive_eval）
├── tests/                    # 契约、物理回归与世界模型单元测试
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

# 训练 Stage B 通用键盘执行控制器
.\.venv\Scripts\python.exe -m src.controller.train --config configs/controller/exec_base.yaml

# 启动 3D 实时随机原语推理工作台（http://127.0.0.1:8000）
.\.venv\Scripts\python.exe -m src.workbench.app --config configs/workbench/default.yaml
```

## 核心接口契约

- **输入（Tier 1 → Tier 2）**：`list[KeyStrokeCommand]`，经 `encode_goal_horizon()` 投影为手心平移等变 `(max_events, 7)` 连续前瞻张量。
- **物理环境（`src/env/`）**：88 键 + `bio22` 22-DoF 仿生右手，`166D` 平移等变 Markov 观测（含局部键面相对坐标与黑白键几何）、`22D` 归一化动作，内置击键峰值角速度物理力度传感与 `snapshot()/restore()`。
- **具身世界模型（`src/world_model/`）**：`BaseEmbodiedWorldModel` 统一接口，将自身本体（`wrist + 5 shared fingers`）与局部乐器接触场（`15 local keys`）实体解耦，支持多步开环推演与物理/本体探针解码。
