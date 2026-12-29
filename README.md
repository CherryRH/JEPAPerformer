# JEPAPerformer

以**具身灵巧手世界模型**为核心的 MuJoCo 88 键音乐会钢琴动作执行研究项目。系统将**演奏意图规划（Tier 1）**与**具身动作实施（Tier 2）**解耦，当前主线聚焦 Tier 2：让灵巧手在无固定曲目绑定的前提下，具备物理理解力、自身理解力与动作间高效衔接能力。

- 工程铁律与工作流：[AGENTS.md](AGENTS.md)
- 当前活跃周报：[docs/weekly/2026-W53.md](docs/weekly/2026-W53.md)

## 仓库路由

```text
JEPAPerformer/
├── AGENTS.md                 # 工程规范、零魔法数字红线与交付自检
├── configs/                  # 唯一参数配置源（物理、模型、控制、评测）
│   └── env/piano88_bio22.yaml
├── src/
│   ├── contracts/            # Tier 1 / Tier 2 解耦契约（MotorCommand / GoalHorizon）
│   └── env/                  # 88 键 MuJoCo 钢琴 + bio22 22-DoF 灵巧手仿真
├── eval/                     # 只读泛化评测套件（受保护，禁止刷分修改）
├── tests/                    # 契约单元测试与物理可达性/力度回归测试
├── web/                      # Three.js 3D 可视化前端
└── docs/weekly/              # 活跃周报与 archive/ 历史周报归档
```

## 常用命令（Windows PowerShell 5.1）

```powershell
# 安装依赖
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 运行单元测试与物理回归测试
.\.venv\Scripts\pytest.exe -v tests/
```

## 核心接口契约

- **输入（Tier 1 → Tier 2）**：`list[KeyStrokeCommand]`（键位、起音时间、保持时值、目标力度），经 `encode_goal_horizon()` 投影为手心平移等变 `(max_events, 7)` 连续前瞻张量。
- **物理环境（`src/env/`）**：88 键（A0–C8）+ `bio22` 22-DoF 仿生右手，`136D` 平移等变 Markov 观测、`22D` 归一化动作，内置琴键击键峰值角速度物理力度传感与 `snapshot()/restore()`。
