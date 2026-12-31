# src/data

## 模块职责
生成无乐谱物理探索数据（Stage A）、键盘动作原语序列以及双手完整乐谱语料库解析与在线增强采样（Stage B）。

## 核心输入/输出契约
- 输入：`ExploreConfig`（`configs/data/explore_*.yaml`）、`PrimitivesConfig`（`configs/data/primitives_base.yaml`）或 `MidiCorpusConfig`（`configs/data/midi_corpus.yaml`）。
- 输出：Stage A 物理轨迹 `.npz` 字典、`DualHandScore`（完整左右手音符矩阵），或 Stage B `PrimitiveEpisode`（含 `list[KeyStrokeCommand]` 与初始腕位）。

## 入口文件说明
- `exploration.py`：5 类无乐谱物理探索多进程采样器。
- `primitives.py`：5 类键盘动作原语生成器（力度、时值、和弦、大跳、混合）。
- `score_parser.py`：MusicXML（`.mxl`/`.musicxml`）与 MIDI 双手乐谱解析器（保留完整左右手与连音/八度记号）。
- `fetch_corpus.py`：开放钢琴教材与古典曲库下载及双手索引构建脚本。
- `midi_corpus.py`：双手语料库加载器、可弹奏过滤、4 维在线增强切片采样与完整曲目构建器。
