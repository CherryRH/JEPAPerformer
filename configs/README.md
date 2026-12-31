# configs

## 模块职责
集中存放环境物理、探索/原语数据、世界模型、控制器与只读评测的全部可变参数，确保 `src/` 零魔法数字。

## 核心输入/输出契约
- 输入：各子模块通过显式配置加载器读取对应 YAML 文件。
- 输出：强类型不可变配置对象（dataclass），注入至 `src/` 与 `eval/`。

## 入口文件说明
- `env/piano88_bio22.yaml`、`env/piano88_bio22_listening.yaml`：88 键钢琴 + `bio22` 物理、指间碰撞与声学编码参数。
- `listening/reward_*.yaml`：三原则真实物理听觉回报权重配置。
- `data/explore_*.yaml`、`data/primitives_base.yaml`、`data/midi_corpus.yaml`：Stage A 物理探索、Stage B 键盘原语与双手完整乐谱语料库配置。
- `world_model/wm_mlp.yaml`、`world_model/wm_token_*.yaml`：世界模型、几何精度与声学探针配置。
- `controller/exec_*.yaml`、`controller/ppo_*.yaml`：Stage B 潜空间想象与 Stage C 真实物理听觉 PPO 配置。
- `eval/world_model.yaml`、`eval/primitives.yaml`、`eval/songs.yaml`：只读评测套件配置。
- `workbench/default.yaml`：3D 具身键盘工作台服务端与实时推流配置。
