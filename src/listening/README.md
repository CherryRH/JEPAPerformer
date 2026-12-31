# src/listening

## 模块职责
基于真实 MuJoCo 物理发声事件流实现“以听为核心”的三原则价值函数，支持逐帧声学保真模式与连续音游 Hold 音符生命周期判定状态机（首判、晚接过渡带、按比例保持、尾判、Miss 惩罚、连击与 Full Combo 奖励）。

## 核心输入/输出契约
- 输入：目标 `list[KeyStrokeCommand]`、`StepResult`、步前后腕位/动作与 `ListeningRewardConfig`（来自 `configs/listening/*.yaml`）。
- 输出：`ListeningRewardBreakdown`（`total`、`r_sound`、`r_onset`、`r_sustain`、`r_extra`、`r_reach`、`r_bio`）及 `HoldNoteJudge` 提供的 `16D` 非对称 Critic 特权状态向量。

## 入口文件说明
- `config.py`：`ListeningRewardConfig` 与 YAML 加载器。
- `reward.py`：`compute_reach_potential()`、`compute_listening_reward()` 与 `HoldNoteJudge`。
- `tracker.py`：`ObsAcousticTracker`（从在线 Markov 观测实时重建对称 `HeardSound` 张量）。
- `__init__.py`：对外统一导出听觉回报、状态机判定器与追踪符号。
