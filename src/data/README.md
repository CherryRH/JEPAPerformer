# src/data

## 模块职责
生成无乐谱物理探索数据（Stage A）与任务无关的键盘动作原语序列（Stage B），零固定曲目绑定。

## 核心输入/输出契约
- 输入：`ExploreConfig`（`configs/data/explore_base.yaml`）或 `PrimitivesConfig`（`configs/data/primitives_base.yaml`）。
- 输出：Stage A 物理轨迹 `.npz` 字典，或 Stage B `PrimitiveEpisode`（含 `list[KeyStrokeCommand]` 与初始腕位）。

## 入口文件说明
- `exploration.py`：5 类无乐谱物理探索多进程采样器。
- `primitives.py`：5 类键盘动作原语生成器（力度梯度、时值、和弦复调、大跳换把、随机混合）。
