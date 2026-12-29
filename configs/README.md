# configs

## 模块职责
集中存放环境物理、物理探索数据、世界模型与只读评测的全部可变参数，确保 `src/` 零魔法数字。

## 核心输入/输出契约
- 输入：各子模块通过显式配置加载器读取对应 YAML 文件。
- 输出：强类型不可变配置对象（dataclass），注入至 `src/` 与 `eval/`。

## 入口文件说明
- `env/piano88_bio22.yaml`：88 键钢琴 + `bio22` 22-DoF 灵巧手物理、力度标定与 `GoalHorizon` 参数。
- `data/explore_base.yaml`：无乐谱 5 类物理探索采样参数。
- `world_model/wm_*.yaml`：MLP 基线与实体解耦 Token JEPA 世界模型配置。
- `eval/world_model.yaml`：只读 Stage A 世界模型评测配置。
