---
name: Architecture / Refactor Task
about: 模块重构、接口契约定义或工程基础设施建设
title: "[REFACTOR] "
labels: ["refactor"]
---

## 目标模块
- 路径：`src/...` / `configs/...` / `eval/...`

## 接口契约（Inputs / Outputs）
- 输入：
- 输出：
- 配置项（全部落入 `configs/`）：

## 验收标准（DoD）
- [ ] 无魔法数字，所有可变参数由 `configs/` 显式传入
- [ ] 同级 `README.md` 已同步更新且不超过 40 行
- [ ] 对应单元测试通过（含物理回归测试如适用）
- [ ] 未改动只读 `eval/`（如确需修改已获单独审批）
