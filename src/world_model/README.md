# src/world_model

## 模块职责
实现无乐谱 Stage A 具身灵巧手 JEPA 世界模型，利用物理坐标几何空间注意偏置与手腕动作广播建模自身运动学与局部琴键接触动力学，支持多步开环潜空间推演与物理探针解码。

## 核心输入/输出契约
- 输入：归一化 Markov 观测 `(B, 166)`（配合注册观测均值/方差缓冲还原物理米级坐标）与归一化控制动作序列 `(B, H, 22)`，全部超参由 `configs/world_model/*.yaml` 传入。
- 输出：潜空间状态 `Z`、多步开环推演 `Z_{1..H}` 及物理探针字典（局部键深、键角速度、击键速度、5 指尖 3D 位姿、接触力，以及可选的发声/延音事件概率）。

## 入口文件说明
- `config.py`：世界模型架构、几何注意偏置、MLP 探针与训练损失权重 YAML 加载器。
- `models.py`：`BaseEmbodiedWorldModel`、`MonolithicMLPJEPA` 与带几何空间偏置的 `FactorizedTokenJEPA`。
- `losses.py`：多步 Roll-JEPA、`SADL` 防坍缩、毫米级指尖 3D 位姿/指间距与接触物理探针损失。
- `train.py`：训练与自动调用只读 `eval/world_model_eval.py` 评测的 CLI 入口。
