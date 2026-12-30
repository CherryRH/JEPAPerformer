---
name: Experiment Proposal
about: 提出新的研究假设或对照实验（单变量原则）
title: "[EXP] "
labels: ["experiment"]
---

## 关联周报与分支
- 周报：`docs/weekly/2026-Wxx.md`
- 分支：`exp/wXX-...`

## 研究假设（Hypothesis）
> 明确说明要验证的单一架构/方法假设，禁止与超参微调混做。

## 变更范围与配置
- 涉及模块：`src/...`
- Baseline Config：`configs/...`
- 实验 Config：`configs/...`

## 预期验证指标（使用只读 `eval/`）
- 主要观察指标：
- 需监控的潜在退化项 / 边界条件：

## 判定标准（Success / Dead End）
- 成立条件：
- 证伪条件（若证伪需记录至本周周报 Dead Ends）：
