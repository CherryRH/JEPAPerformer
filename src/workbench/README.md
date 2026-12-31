# src/workbench

## 模块职责
提供 FastAPI + WebSocket 3D 具身键盘工作台服务端，驱动 MuJoCo 实时完整曲目与随机原语推理、多检查点切换、听觉闭环回报分解与物理力度音频事件推流。

## 核心输入/输出契约
- 输入：`WorkbenchConfig`（`configs/workbench/default.yaml`）、双手语料库（`data/midi_corpus/`）、控制器检查点（`checkpoints/*/controller.pt`）与前端 WebSocket 指令。
- 输出：50 Hz 3D 刚体位姿、琴键深度/触发事件、实时 `Target vs Heard` 声学对比、三原则听觉回报分解与五指分工遥测流。

## 入口文件说明
- `app.py`：`WorkbenchSession`、`LiveControllerRunner`、`create_app()` 与 Uvicorn CLI 入口。
- `__init__.py`：对外导出配置加载器与应用工厂。
