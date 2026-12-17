# RAG 与 Agent 离线评测

`python -m app.data_pipeline gold` 生成 180 条原基线和 60 条人工审核的多相关项主题题。单答案题报告 Recall/HitRate/MRR/nDCG，多答案题单独以 Precision@5 0.60 为门槛。`python -m evals.rag_eval` 逐例 checkpoint，并检查实时路由、已验证来源比例、许可警告和引用可追溯率。单条 Qdrant 超时或检索异常会写成失败 checkpoint 并继续后续样本；同一配置再次运行时只复用成功项，失败项会重试，正式报告要求成功覆盖率至少 98%。

`python -m evals.rag_benchmark --root /disk/yaningtian/trip-planner` 分别报告热 Qdrant 与完整 embedding+检索+rerank 的 P50/P95；冷启动不计入热路径门槛。

TP-RAG 使用 `sha256(query) % 10` 固定拆分：`--split dev` 取 0–1 桶（20%），`--split test` 取 2–9 桶（80% 冻结测试）。先在 v4 开发集运行 `--ablations`，再用 `python -m evals.tune_tp_weights <dev_rows.jsonl>` 以 0.05 步长搜索父级融合权重；不得用冻结测试集调参。每例都写入 checkpoint，可中断续跑。

TP 专项只评价 POI/轨迹层，生产 240 金标则评价权威资料、私有资料和 TP 历史资料的最终组合。TP 门禁为 Candidate HitRate@20 ≥ 0.98、Precision@5 ≥ 0.60、HitRate@5 ≥ 0.90、MRR@5 ≥ 0.70、nDCG@5 ≥ 0.60、同城/天数约束准确率 ≥ 0.98、近重复率 ≤ 0.20。未通过时不得切换别名或继续 Agent 全量评测。

Agent 评测按门禁分阶段执行，固定抽样种子保证样本稳定：

```bash
python -m evals.agent_eval --suite all --stage smoke --run-id agent-smoke-v1
python -m evals.agent_eval --suite all --stage pilot --run-id agent-pilot-v1
python -m evals.agent_eval --suite all --stage full --full --confirm-full --run-id agent-full-v1
```

Smoke 为 150 条，Pilot 为 750 条，Full 执行 ChinaTravel 2,905、TP-RAG 2,348、Open-Travel 250，共 5,503 条。默认并发为 2、每例最多重试 3 次；每例立即原子写入 checkpoint。Checkpoint 带配置指纹，只有模型、Prompt、样本集合和抽样种子一致时才允许续跑。报告同时给出 coverage、缺失样本、API 返回的 Token 用量和实际响应模型。

ChinaTravel 结果直接交给固定版本上游的 schema、commonsense、hard-constraint 与 preference evaluator；TP-RAG 和 Open-Travel 也先通过本地输出 Schema，并只允许一次不改变事实的结构修复。TP-RAG 报告 POI grounding、热门/参考轨迹覆盖、时间顺序与常识错误；Open-Travel 未发布可执行评分器，因此报告参考工具序列的 Precision/Recall、回答完成率，并按五个子任务拆分。原始输入、输出和逐例明细只保存在 `/disk`，仓库只保留脱敏摘要。

## 项目能力评测（简历指标）

公开基准回答“能否完成通用 benchmark”，项目能力集回答“生产 Harness 在本项目边界内是否可靠”。`product_eval` 直接复用生产 `HarnessRuntime`、真实工具注册、SQLite checkpoint 和计划校验，不使用另一套 prompt-only 模拟 Agent：

```bash
python -m evals.product_eval --run-id product-smoke-v1 --confirm-live
```

任务文件支持相对日期占位符，运行时会把 `{TODAY+N}` 固化为实际日期。报告给出任务成功率、结束状态正确率、工具 Precision/Recall、禁止工具通过率、参数合法率、计划 Schema/硬约束/预算完整性通过率、POI grounding 率、P50/P95、平均模型轮次、工具调用数和真实 API Token。`finish_run` 和只读的 `inspect_conversation` 属于控制面，不进入领域工具 Precision；其他多余外部调用会降低该指标。配置指纹覆盖任务集、模型、协议、Prompt、Harness、工具注册和规划器代码，只有成功 checkpoint 会复用，失败项会重试。指标必须同时注明任务数、覆盖率、模型、配置指纹和运行日期；覆盖率不足或失败 checkpoint 尚未重试时，不得作为正式简历数字。

项目集与外部 benchmark 分开报告：前者用于解释工程可靠性和业务约束，后者用于横向可比性。逐例产物仍只写入 `/disk`，不得提交包含用户数据、供应商响应或模型原文的 checkpoint。
