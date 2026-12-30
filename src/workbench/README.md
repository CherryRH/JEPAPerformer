# src/workbench

## 模块职责
提供 FastAPI + WebSocket 3D 具身键盘工作台服务端，驱动 MuJoCo 实时随机动作原语推理、多检查点切换与物理力度音频事件推流。

## 核心输入/输出契约
- 输入：`WorkbenchConfig`（`configs/workbench/default.yaml`）、控制器检查点（`checkpoints/*/controller.pt`）与前端 WebSocket 控制指令。
- 输出：50 Hz 3D 刚体位姿、琴键深度/触发事件（含物理力度）、实时目标原语与在线泛化指标流。

## 入口文件说明
- `app.py`：`WorkbenchSession`、`LiveControllerRunner`、`create_app()` 与 Uvicorn CLI 入口。
- `__init__.py`：对外导出配置加载器与应用工厂。
