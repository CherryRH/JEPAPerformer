# src/listening

## 模块职责
基于真实 MuJoCo 物理发声事件流实现“以听为核心”的三原则价值函数（全 88 键声学保真度 + 手宽外势能塑形 + 极简宏观平滑/悬停能耗）。

## 核心输入/输出契约
- 输入：目标 `list[KeyStrokeCommand]`、已匹配指令集合、`StepResult`、步前后腕位/动作与 `ListeningRewardConfig`（来自 `configs/listening/*.yaml`）。
- 输出：`ListeningRewardBreakdown`（`total`、`r_sound`、`r_onset`、`r_sustain`、`r_extra`、`r_reach`、`r_bio`）。

## 入口文件说明
- `config.py`：`ListeningRewardConfig` 与 YAML 加载器。
- `reward.py`：`compute_reach_potential()` 与 `compute_listening_reward()`。
- `tracker.py`：`ObsAcousticTracker`（从在线 Markov 观测实时重建对称 `HeardSound` 张量）。
- `__init__.py`：对外统一导出听觉回报与追踪符号。
