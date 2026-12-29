# src/data

## 模块职责
生成无乐谱、任务无关的灵巧手物理探索交互数据，覆盖力度梯度击键、随机和弦、错落触键、手腕平移与平滑随机探索。

## 核心输入/输出契约
- 输入：`ExploreConfig`（来自 `configs/data/explore_base.yaml`）、集数与随机种子。
- 输出：包含 `obs`、`actions`、`tip_pos_rel`、`forces`、`local_strike_vel` 与 episode 索引的轨迹字典 / `.npz` 文件。

## 入口文件说明
- `exploration.py`：配置加载器、5 类物理探索原语生成器及多进程采样管线。
- `__init__.py`：对外导出采样与持久化接口。
