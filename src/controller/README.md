# src/controller

## 模块职责
Stage B/C 具身演奏控制器：在 JEPA 世界模型潜空间想象冷启后，通过真实 MuJoCo 物理的纯听觉 PPO（支持非对称特权 Critic、解耦 KL/Value 更新与余弦探索退火）完成毫米级精细控制。

## 核心输入/输出契约
- 输入：世界模型 21-Token 潜状态 `Z_t`、`GoalHorizon` `(8, 7)` 与 `HeardSound` `(8, 7)` 声学事件流，以及 `ControllerConfig` / `PPOConfig`；训练期 Critic 可选接收仿真器 `14D` 特权状态。
- 输出：22 维归一化执行动作 `[-1, 1]^22` 与 `controller.pt` 检查点。

## 入口文件说明
- `policy.py`：`GoalConditionedTokenController`（含 `Goal ↔ Heard` 听觉残差注意力、几何边偏置与五指独立头）。
- `critic.py`：Symlog Two-Hot 分布式 Twin-Q 潜空间价值网络。
- `mpc.py`：测试期潜空间 MPPI 在线规划器。
- `train.py`：Stage B Dyna 可微潜空间想象与听觉自模仿训练入口。
- `ppo.py`：Stage C 真实 MuJoCo 物理多进程循环 PPO（支持冻结或小学习率解冻世界模型编码器及非对称特权 Critic）训练入口。
- `config.py`：Stage B YAML 配置加载器。
