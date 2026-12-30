# src/controller

## 模块职责
基于 Stage A 实体解耦世界模型，实现消费通用 `GoalHorizon` 连续指令的具身灵巧手执行与衔接控制器，融合 Twin-Q 真实物理反馈 Critic、前置 Hindsight 锚定与测试期在线 Latent MPC 规划。

## 核心输入/输出契约
- 输入：世界模型实体 Token `Z_t (B, 21, d_token)`、`GoalHorizon (B, 8, 7)`、对称听觉反馈 `HeardSound (B, 8, 7)`、精确指尖坐标 `tip_x_norm` 及逐肢体 GRU 隐状态。
- 输出：5 指完全独立动作头输出的 `22D` 归一化动作 `[-1, 1]^22` 与更新后的 GRU 隐状态。

## 入口文件说明
- `config.py`：控制器、Critic、MPC 与 Dyna 训练 YAML 加载器。
- `policy.py`：`GoalConditionedTokenController`（听觉残差交叉注意力 + 6D 几何注意力 + 逐肢体 GRU + 5 指独立头）。
- `critic.py`：`TwinQLatentCritic`（支持 Symlog Two-Hot 分布式价值回归的潜空间双 Q 网络）。
- `mpc.py`：`LatentMPCPlanner`（推理期多候选潜空间推演 + Critic 重排规划器）。
- `train.py`：Dyna 采样、WM 协同适应、Hindsight 锚定、Critic 与潜空间想象混合训练 CLI。
