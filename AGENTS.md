# AGENTS.md — JEPAPerformer 工程规范

本文件明确当前代码边界、本机运行命令与实验纪律。

## 1. 代码边界

- **主线实现**：88 键钢琴 + `bio22`（22-DoF）+ `PianoINTACTZero88`
  - `jepa_performer/instruments/piano_88key/`
    - `hands.py`：手部后端（`bio22` 默认，`legacy16` 兼容，`shadow22` 预留槽位）
    - `scene_builder.py`：88 键全尺寸 MuJoCo MJCF 场景构建
    - `env.py`：50Hz 物理环境（`bio22` 观测 `136D` / 动作 `22D`）
    - `hanon.py`：14 首固定评测曲、`218D` 乐谱特征、`PerformanceTracker88` 指标与误触分类器
    - `curriculum.py`：100% 程序化 12 调钢琴技法课程（训练零评测曲泄露）
  - `jepa_performer/jepa/`
    - `intact_zero_88.py`：主线模型（`--arch mlp | token | token_v2`）与并行 Dyna 训练循环
    - `losses.py`：SADL 防坍缩损失与 `effective_rank`（SVD 在 CPU 上执行以兼容 XPU）
    - `benchmark.py`：统一可拓展评测入口（`eval`、`diag`、`biomech` 套件与 `--compare`）
    - `eval_88.py`：多扰动严格评测（默认 `--trials 5 --wrist-jitter-mm 15 --seed 42`）
    - `diagnose_88.py`：世界模型误差、误触分类、执行器时延、坐标失配、逆动力学与意图分布诊断
  - `jepa_performer/server/app.py` + `web/`：React + Three.js 3D 可视化工作台（默认加载 `checkpoints/piano_88key_jepa_rl.pt`）
- **兼容基线（单独报告，勿与主线混用）**：
  - `jepa_performer/jepa/pretrain_88.py`、`train_rl_88.py`、`model.py`：早期 `legacy16`（16-DoF）PPO 与通用模块。

## 2. 本机环境与常用命令（Windows PowerShell 5.1）

- 始终使用 `.\.venv\Scripts\python.exe` 与 `.\.venv\Scripts\pytest.exe`。
- 本机搭载 Intel Arc B390 GPU，训练脚本自动检测 `cuda -> xpu -> cpu`。
- PowerShell 5.1 下前端构建必须使用 `npm.cmd`（不要用 `npm`）。
- PowerShell 5.1 禁止使用 bash 的 `&&` / `||`，改用 `;` 并检查 `$LASTEXITCODE`。

```powershell
# 单元测试（改动 env / hands / hanon / intact_zero_88 / benchmark 后必跑）
.\.venv\Scripts\pytest.exe -v tests/

# 训练（可选 --arch mlp | token | token_v2）
.\.venv\Scripts\python.exe -m jepa_performer.jepa.intact_zero_88 --arch token_v2 --rounds 16 --workers 8 --onset-lead-steps 1

# 统一评测与横向对比
.\.venv\Scripts\python.exe -m jepa_performer.jepa.benchmark --tag run_name --suites eval,diag,biomech
.\.venv\Scripts\python.exe -m jepa_performer.jepa.benchmark --compare e3 e4a e4b

# 启动 3D 工作台 / 构建前端
.\.venv\Scripts\python.exe run_workbench.py --host 127.0.0.1 --port 8000
cd web; npm.cmd run build
```

## 3. 实验与评测纪律

1. **单变量对照**：每次只改一个核心机制；覆盖默认报告前使用 `benchmark.py --tag <name>` 独立归档。
2. **多维度综合评估**：不要仅凭单次标称 `Frame F1` 下结论，应同时对照：
   - 5-trial（`±15 mm` 扰动）`Frame F1 (mean ± std)`、`Onset F1 @50ms`、`Note+Offset F1`、`Uninterrupted Hold`
   - 误触分解（`retrigger` / `timing` / `neighbor` / `release_tail` / `other`）
   - 生物力学与手部形态（`min_tip_sep`、`overlap<12mm`、`crossing`、`idle_vel`、`abd_rms`、`wrist_mm_per_note`）
3. **路线分开报告**：`bio22`（程序化课程 + INTACT-Zero）与 `legacy16`（PPO）分开统计。
4. **物理回归保护**：改动 `hands.py` 或 `scene_builder.py` 后，必须通过 `test_bio22_all_five_fingers_reach_and_release_white_and_black_keys`。

## 4. 文档职责分工

| 文档 | 职责 |
| :--- | :--- |
| `AGENTS.md` | 工程边界、环境命令与实验纪律 |
| `docs/JEPA_ARCHITECTURE.md` | 当前生效实现、张量契约、骨干变体与评测体系 |
| `docs/HISTORY.md` | 历史阶段与消融结果归档 |
| `docs/research/` | 独立研究笔记（不作为代码命名依据） |
