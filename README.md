# JEPA Performer

轻量级 **MuJoCo 88 键音乐会钢琴仿真 + 自监督 JEPA 世界模型 + 无专家能量最小化把位涌现** 具身演奏研究项目，内置统一的 3D Web 仿真工作台与实时物理触发钢琴音频合成。

- 核心 JEPA 架构与实验记录详见：[docs/JEPA_ARCHITECTURE.md](docs/JEPA_ARCHITECTURE.md)

## 核心特性

1. **88 键全尺寸 MuJoCo 钢琴（A0–C8）+ 16-DoF 可控右手**
   - 88 个实体铰链琴键（真实配重回弹刚度、阻尼与下压角速度力度触发）；
   - 16-DoF 仿生右手：手腕 4-DoF（`x/y/z/roll`）+ 拇指/小指旋转外展 2-DoF（掌指关节 Z 轴铰链，无断节）+ 五指 MCP/PIP 屈伸 10-DoF；
   - 77 维手心局部平移等变状态观测，单核仿真速度 > 550 steps/s。
2. **标准《哈农练指法》No.1–20 右手曲库**
   - `hanon_01` – `hanon_15`：训练集；
   - `hanon_16` – `hanon_20`：零样本（Zero-Shot）留出测试集。
3. **无专家自发涌现训练管线（Route A）**
   - **阶段 1（纯自监督 JEPA 世界模型预训练）**：无乐谱、无专家规则，仅通过随机物理探索训练 `StateEncoder + SADL 防坍缩 + Roll-JEPA 8 步潜空间预测器`；
   - **阶段 2（能量最小化闭环 RL）**：零 DP 把位规划、零指法标注，仅依靠「音符命中 − 误触 + 最近指势能 − 手腕移动能耗」自发涌现把位保持与多指协同。
4. **统一 Web 3D 仿真工作台**
   - FastAPI + WebSocket 实时同步 MuJoCo 刚体变换至 Three.js 60fps 3D 视口；
   - Web Audio 多泛音音乐会钢琴实时合成（力度耦合音色亮度 + 音乐厅混响）与自动聚焦 Piano Roll。

## 快速开始（新机器迁移）

### 1. 安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 构建 Web 工作台前端
npm --prefix web install
npm --prefix web run build
```

### 2. 运行测试

```bash
PYTHONPATH=. pytest -v tests/
```

### 3. 训练流程（两阶段无专家涌现）

```bash
# 阶段 1：纯自监督 88 键 JEPA 世界模型预训练（约 2-3 分钟）
PYTHONPATH=. python -m jepa_performer.jepa.pretrain_88 --episodes 90 --epochs 20

# 阶段 2：能量最小化闭环 PPO 把位涌现训练（高核数机器可调大 --num-envs 16 --updates 600）
PYTHONPATH=. python -m jepa_performer.jepa.train_rl_88 --num-envs 8 --updates 220

# 阶段 3：在《哈农》No.1-20（含零样本 No.16-20）上跑闭环评测
PYTHONPATH=. python -m jepa_performer.jepa.eval_88
```

### 4. 启动统一 Web 工作台

```bash
PYTHONPATH=. python run_workbench.py --host 127.0.0.1 --port 8000
```

浏览器打开 `http://127.0.0.1:8000` 即可观看 3D 演奏、听实时物理发声并查看 `JEPA Lab` 评测数据。

## 项目结构

```text
JEPAPerformer/
├── docs/
│   └── JEPA_ARCHITECTURE.md          # 核心 JEPA 架构、数学公式与实验记录
├── jepa_performer/
│   ├── core/                         # 统一乐器抽象 BaseInstrumentEnv & 轨迹录制器
│   ├── instruments/
│   │   ├── registry.py               # 乐器注册表
│   │   └── piano_88key/              # 88 键钢琴 MJCF、物理环境与《哈农》No.1-20
│   ├── jepa/                         # SADL、Roll-JEPA、自监督预训练与能量最小化 RL
│   └── server/app.py                 # FastAPI + WebSocket 工作台服务
├── web/                              # Three.js 3D 视口 + Web Audio 钢琴合成器
├── tests/                            # 88 键物理、关节连通性与服务端测试
└── run_workbench.py                  # 一键启动入口
```
