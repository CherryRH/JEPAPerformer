# src/contracts

## 模块职责
定义演奏意图层（Tier 1）与具身灵巧手执行层（Tier 2）之间的显式数据契约及观测张量布局。

## 核心输入/输出契约
- 输入：`list[KeyStrokeCommand]`、当前仿真时间、当前手腕坐标与 `GoalHorizonConfig`。
- 输出：手心平移等变的 `(max_events, 7)` 连续目标张量、`NoteEvent`、`StepResult`、`ObsLayout`。

## 入口文件说明
- `types.py`：核心 dataclass 契约与 `encode_goal_horizon()` 编码器。
- `__init__.py`：对外统一导出契约符号。
