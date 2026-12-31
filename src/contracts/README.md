# src/contracts

## 模块职责
定义演奏意图层（Tier 1）与具身灵巧手执行层（Tier 2）之间的显式数据契约及观测张量布局。

## 核心输入/输出契约
- 输入：`list[KeyStrokeCommand]` 或真实物理发声记录 `list[SoundEventRecord]`、当前时间、腕位与对应编码配置。
- 输出：手心平移等变且完全同构的 `(max_events, 7)` 目标张量（`GoalHorizon`）与听觉反馈张量（`HeardSound`）、`NoteEvent`、`StepResult`、`ObsLayout`。

## 入口文件说明
- `types.py`：核心 dataclass 契约、`encode_goal_horizon()` 与对称的 `encode_heard_sound()` 编码器。
- `__init__.py`：对外统一导出契约符号。
