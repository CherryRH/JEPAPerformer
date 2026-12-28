# JEPA Performer

轻量级 **MuJoCo 88 键音乐会钢琴仿真 + 自监督 JEPA 世界模型 + 无专家具身演奏** 研究项目，内置 3D Web 可视化工作台与实时物理触发钢琴音频合成。

- 当前架构与张量契约：[docs/JEPA_ARCHITECTURE.md](docs/JEPA_ARCHITECTURE.md)
- 工程规范与常用命令：[AGENTS.md](AGENTS.md)
- 历史演进归档：[docs/HISTORY.md](docs/HISTORY.md)

## 当前实现概览

1. **88 键全尺寸 MuJoCo 钢琴（A0–C8）+ 可插拔灵巧右手**
   - **`bio22`（默认）**：22-DoF 仿生右手（腕部 5-DoF + 拇指 5-DoF + 其余四指各 3-DoF 含独立外展），`136D` 平移等变观测、`22D` 归一化动作，预留 `shadow22` 插槽；
   - **`legacy16`（兼容基线）**：16-DoF 简易右手（腕部 4-DoF + 拇/小指外展 2-DoF + 五指屈伸 10-DoF），`77D` 观测。
2. **程序化训练课程 + 留出评测曲库**
   - 训练曲库（[curriculum.py](jepa_performer/instruments/piano_88key/curriculum.py)）：12 大小调程序化生成连奏、分解和弦、柱式和弦、琶音，训练过程零评测曲泄露；
   - 评测曲库（[hanon.py](jepa_performer/instruments/piano_88key/hanon.py)）：14 首固定评测曲（Hanon No.1–20 + 黑键移调与和弦/旋律混合曲），输出 `218D` 手心等变乐谱特征。
3. **INTACT-Zero 模型与三种可选骨干（[intact_zero_88.py](jepa_performer/jepa/intact_zero_88.py)）**
   - 自监督 `SADL + Roll-JEPA + 物理探针 + 逆动力学`，配合 Hindsight 意图对齐与可微潜空间想象（自动检测 `CUDA / Intel XPU / CPU` + 多进程 MuJoCo 采样）；
   - `--arch` 支持三种并行骨干：`mlp`（残差 MLP）、`token`（Token Cross-Attention 编码与意图头）、`token_v2`（当前默认检查点：在 `token` 基础上使用分指隔离动作头与指尖防撞间距约束）。
   - 另保留 `legacy16` PPO 兼容基线（[pretrain_88.py](jepa_performer/jepa/pretrain_88.py) + [train_rl_88.py](jepa_performer/jepa/train_rl_88.py)）。
4. **统一评测模块与 3D Web 工作台**
   - [benchmark.py](jepa_performer/jepa/benchmark.py) 通过 `@register_suite` 统一集成 `eval`（多扰动严格指标 + 误触分类）、`diag`（世界模型与逆动力学诊断）和 `biomech`（指尖间距、挤压率、交叉率、闲置指速度、侧摆幅值）；
   - FastAPI + WebSocket 实时同步 MuJoCo 至 Three.js 60fps 3D 视口 + Web Audio 合成（[run_workbench.py](run_workbench.py)）。

## 快速开始

```powershell
# 1. 安装依赖（Windows PowerShell 5.1 使用 .venv 与 npm.cmd）
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd web; npm.cmd install; npm.cmd run build; cd ..

# 2. 运行单元测试
.\.venv\Scripts\pytest.exe -v tests/

# 3. 训练（可选 --arch mlp | token | token_v2）
.\.venv\Scripts\python.exe -m jepa_performer.jepa.intact_zero_88 --arch token_v2 --rounds 16 --workers 8 --onset-lead-steps 1

# 4. 统一评测与横向对比
.\.venv\Scripts\python.exe -m jepa_performer.jepa.benchmark --tag my_run --suites eval,diag,biomech
.\.venv\Scripts\python.exe -m jepa_performer.jepa.benchmark --compare e3 e4a e4b

# 5. 启动 3D Web 工作台
.\.venv\Scripts\python.exe run_workbench.py --host 127.0.0.1 --port 8000
```

## 项目结构

```text
JEPAPerformer/
├── AGENTS.md                        # 工程边界、环境命令与实验纪律
├── docs/
│   ├── JEPA_ARCHITECTURE.md         # 当前实现架构与张量契约
│   ├── HISTORY.md                   # 历史演进归档
│   └── research/                    # 独立研究笔记归档
├── jepa_performer/
│   ├── core/                        # 乐器抽象 BaseInstrumentEnv 与录制器
│   ├── instruments/
│   │   ├── registry.py              # 乐器注册表
│   │   └── piano_88key/             # 88 键钢琴 MJCF、bio22/legacy16 手部、课程、评测曲库
│   ├── jepa/                        # intact_zero_88、losses、benchmark、eval_88、diagnose_88
│   └── server/app.py                # FastAPI + WebSocket 工作台服务
├── web/                             # Three.js 3D 视口 + Web Audio 钢琴合成器
├── tests/                           # 物理可达性、模型前向/反向、指标与服务端测试
└── run_workbench.py                 # 工作台启动入口
```
