## 变更摘要
> 简述本次 PR 解决的问题或验证的假设。

- 关联 Issue：`Closes #`
- 关联主线文档：`docs/YYYY-MM-DD-mainline.md`
- 变更类型：`feat` / `exp` / `tune` / `refactor` / `fix` / `docs`

## 实验对比（如涉及模型/策略/配置变更）
| 配置 (`configs/`) | 核心指标 | Baseline | 变化 | 退化项 / 边界情况 |
| :--- | :--- | :---: | :---: | :--- |
|  |  |  |  |  |

## Definition of Done（交付自检）
- [ ] `src/` 中未引入未进 `configs/` 的硬编码数值或路径
- [ ] 未擅自修改只读 `eval/` 评估逻辑
- [ ] 架构改动未夹带超参微调
- [ ] 修改过的模块同级 `README.md` 与代码一致且 ≤ 40 行；根目录 `README.md` ≤ 100 行
- [ ] 代码注释与 `README` 中无历时性“修改历史”表述
- [ ] 实验结论或 Dead Ends 已精炼记入当前主线文档
- [ ] 单元测试与物理回归测试全部通过
