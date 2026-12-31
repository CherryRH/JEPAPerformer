# src/env

## 模块职责
提供配置驱动的 88 键音乐会钢琴与 `bio22` 22-DoF 仿生右手 MuJoCo 仿真环境，支持物理击键速度传感与状态快照回放。

## 核心输入/输出契约
- 输入：`EnvConfig`（来自 `configs/env/piano88_bio22.yaml`）与 `22D` 物理控制量或 `[-1, 1]^22` 归一化动作。
- 输出：`StepResult`（含 `166D` 平移等变 Markov 观测与局部键面几何、含 `raw_peak_vel` 与归一化力度的 `NoteEvent`、键深/键速、指尖位姿与接触力）。

## 入口文件说明
- `config.py`：YAML 环境配置加载器与强类型 dataclass 定义。
- `scene.py`：88 键与 `bio22` 手部 MJCF 生成器、`22D` 动作解码及自然悬停姿态反解。
- `piano88.py`：`Piano88Bio22Env` 主仿真类（含 `snapshot()` / `restore()` 与实时 `encode_heard_sound()`）。
