# 评审整改与实验状态（2026-11-19）

## 已完成

- Agent 评测口径修正为 ChinaTravel 2,905、TP-RAG 2,348、Open-Travel 250，共 5,503 条。
- 增加 `smoke`（150）、`pilot`（750）、`full`（5,503）确定性分层阶段，checkpoint 绑定模型、Prompt、样本集合与抽样种子的配置指纹。
- 三套输出均有 Schema 门禁和一次有界结构修复；单例异常不会终止整轮，401/402/403 会触发非重试熔断。
- Agent 报告新增 coverage、missing、Token 用量与实际响应模型；未达到 98% 覆盖率不得作为正式全量结果。
- RAG 评测对单条检索超时写失败 checkpoint、继续后续样本，并在同配置续跑时重试失败项。
- 匿名会话、Run、SSE、附件和记忆通过 `X-Device-ID` 做能力绑定；跨设备访问返回 404。旧无归属会话保留但默认隐藏，仅支持本机显式认领。
- 并发恢复改为 SQLite 条件状态迁移，同一 Run 只能被一个恢复请求成功认领。
- Pydantic v2 弃用用法已清理；前端页面、地图与导出能力改为懒加载，并增加首页入口 300 KiB gzip 构建门禁。

## 本轮验证

- 后端：119 项测试通过；仅保留 embedded Qdrant payload index 在测试环境无效的预期警告。
- 前端：18 项测试通过并成功构建。
- 首页初始 JavaScript：197.3 KiB gzip；图片和 PDF 导出分别位于独立动态 chunk。
- 2026-11-19 尝试复验 240 条 RAG 金标时，本机 Qdrant `127.0.0.1:6333` 首条查询超时；随后 `/healthz` 也在 5 秒内无响应。该运行未产生新的质量结论，不能解释为检索指标下降。

## 仍需外部条件的实验

1. 恢复或重启 Qdrant 服务后，重新执行项目金标、TP-RAG 冻结测试和热路径 benchmark；新评测器会从失败项继续。
2. 在本地 `.env` 配置有效 DeepSeek `deepseek-chat` 凭证和额度后，依次运行 smoke、pilot、full。当前环境没有 LLM Key，因此未产生付费调用或伪造新指标。
3. 通过阶段门禁后，将新 Agent 指标和一条正常/一条恢复 Run 的脱敏证据回写主评测报告。

现有 2026-10-26 RAG 指标仍是最近一次完成的正式基线；修复前 733 次 ChinaTravel 成功调用仅保留为历史基线，不与修复后正式结果混合。

## 2026-11-20 实际续跑

- 已重启 Qdrant 1.19.2。此前本地请求超时的直接原因是执行环境继承了格式错误的 `NO_PROXY=http://127.0.0.1:7897`，导致 localhost 请求进入代理；评测命令显式使用 `NO_PROXY=localhost,127.0.0.1,::1` 后恢复。
- 项目金标复验 240/240 完成：Recall@5 1.000、MRR@10 0.903、nDCG@10 0.928、多答案 Precision@5 0.600、实时/无答案路由 0.900、引用追溯 1.000、规则来源验证 1.000。
- 共享机器当前 GPU 和 CPU 负载很高。热态 20 样本复测 Qdrant P95 14.0 ms，但完整链路 P95 408.6 ms，略高于 400 ms 门槛；40 样本轮次受资源争用影响，完整链路 P95 3.41 s。因此本轮延迟不替换 2026-10-26 的正式空闲环境基线。
- 使用 `.env` 中的 `deepseek-flash` 执行 smoke（run ID：`agent-deepseek-flash-smoke-20261120`）。完成 8/150，1 条因 DeepSeek 402 失败，随后额度熔断，141 条未执行；coverage 6.0%，completion 5.33%。
- 已完成请求共记录 72,740 tokens（prompt 10,594，completion 62,146）。当前 9 条 checkpoint 的 ChinaTravel Schema 通过率为 88.89%，样本不足且只覆盖 ChinaTravel，不作为正式模型质量结论。
- Smoke 未达到 98% 覆盖率与 Schema 门禁，因而没有启动 pilot/full。补充 DeepSeek 额度后使用同一 run ID 续跑，成功 checkpoint 会被复用。
