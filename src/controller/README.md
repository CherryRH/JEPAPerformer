# src/controller

## 模块职责
基于 Stage A 实体解耦世界模型，实现消费通用 `GoalHorizon` 连续指令的具身灵巧手执行与衔接控制器（零固定曲目依赖）。

## 核心输入/输出契约
- 输入：世界模型实体 Token `Z_t (B, 21, d_token)` 与手心平移等变前瞻目标张量 `GoalHorizon (B, 8, 7)`。
- 输出：分指隔离的 `22D` 归一化动作 `[-1, 1]^22`（腕部 5D + 拇指 5D + 四指共享 3D×4）。

## 入口文件说明
- `config.py`：控制器架构、Dyna 循环与潜空间想象损失 YAML 加载器。
- `policy.py`：`GoalConditionedTokenController`（Body-to-Goal/Keys Cross-Attention + 分指动作头）。
- `train.py`：Dyna 在线采样、世界模型协同适应与可微多步潜空间想象训练 CLI。
