# Trip Planner Agent Harness 架构说明

## 1. 设计目标

这个版本把原项目中分散的意图识别、工具调用、SSE 进度、会话记忆和结果校验收敛为一个持久化 Agent Harness。模型可以根据上下文选择下一项工具，但不能绕过工具白名单、调用预算、真实地点校验或计划版本控制。

Harness 不提供 Shell、任意文件读写、支付、下单和全局知识管理能力。旅行事实仍由高德、飞猪和 RAG 提供，最终计划继续使用原有 Grounded Planning 校验。

```text
Vue Run 工作台
  → POST /api/harness/.../runs
  → HarnessRuntime
      ├─ ContextBuilder：摘要、计划、最近消息、设备记忆
      ├─ DualProtocolAdapter：native tool_calls / JSON action
      ├─ TravelToolRegistry：领域工具与 Pydantic Schema
      ├─ HarnessLimits：轮数、工具数、并发、总时限
      ├─ HarnessStore：Run、Event、ToolCall、Checkpoint
      └─ finish_run：Artifact 校验、版本提交、用户消息
            ├─ 高德
            ├─ 飞猪
            ├─ Qdrant / BGE
            └─ Grounded Planner
```

## 2. 运行模型

每条用户消息创建一个独立 Run。API 立即返回 `run_id`，后台线程继续执行，前端通过可补读的 SSE 事件观察过程。浏览器断线不会删除 Run；重新连接时传入最后收到的 `seq`，服务端只发送后续事件。

运行状态包括：

```text
queued → running → completed
                 → waiting_input → queued → running
                 → cancel_requested → cancelled
                 → interrupted → queued → running
                 → failed → queued → running
```

服务启动时会把遗留的 `running` 和 `cancel_requested` 标为 `interrupted`。每轮模型响应和工具结果后保存检查点；恢复时优先读取检查点。完整工具结果与 Artifact 在同一个 SQLite 事务中持久化，即使进程恰好在工具完成后退出，也能按 `call_id` 恢复计划或推荐结果。带新用户消息恢复时重建上下文，保证新条件能进入模型。

默认预算为 12 个模型回合、24 次工具调用、4 路只读工具并发和 180 秒总时限。`finish_run` 必须单独调用，防止同一模型回合一边声明完成、一边继续产生副作用。

## 3. 工具和安全边界

工具分为只读检索、受控业务工作流和结束工具：

| 工具 | 作用 | 副作用 |
|---|---|---|
| `inspect_conversation` | 当前计划与版本 | 无 |
| `search_knowledge` | 会话隔离的 RAG | 无 |
| `search_poi` | 高德真实地点 | 无 |
| `get_weather` | 高德近期预报 | 无 |
| `build_grounded_plan` | 检索、编排、回填、攻略、路线、校验 | 只产生候选 Artifact |
| `recommend_travel` | 飞猪商品和高德接驳 | 只产生推荐 Artifact |
| `enrich_plan_guides` | 补充已有计划攻略 | 保存新的已校验版本 |
| `refresh_plan_weather` | 刷新计划天气 | 保存新的已校验版本 |
| `finish_run` | 提交运行结果 | 按 outcome 提交 Artifact |

工具输入由 Pydantic 校验。未知工具和白名单外工具被阻止；工具事件只保存脱敏摘要。`plan_ready` 必须存在 `TripPlan` Artifact，`recommendations_ready` 必须存在推荐 Artifact。

计划提交使用 `base_plan_version` 乐观锁。若另一个 Run 已经更新计划，旧 Run 返回 `PLAN_VERSION_CONFLICT`，不能覆盖最新版。工具调用以 `(run_id, call_id)` 幂等，事件以 `(run_id, seq)` 唯一。Run 同时公开 `last_event_seq`；前端补充追问信息时恢复同一个 `waiting_input` Run，并从该序号继续订阅，避免重放旧消息。

## 4. 双协议模型适配

`HARNESS_TOOL_PROTOCOL` 支持：

- `auto`：优先 OpenAI-compatible `tool_calls`，供应商明确不支持时切换 JSON action。
- `native`：只允许原生 Tool Calling。
- `json`：只使用严格 JSON action。

鉴权、限流和网络错误不会触发协议降级。JSON action 只允许 `tool_calls` 或 `final`，格式错误由现有 JSON 修复机制重试一次。

## 5. API 与事件

核心 API：

- `POST /api/harness/conversations`
- `GET /api/harness/conversations/{id}`
- `POST /api/harness/conversations/{id}/runs`
- `GET /api/harness/runs/{run_id}`
- `GET /api/harness/runs/{run_id}/events?after={seq}`
- `POST /api/harness/runs/{run_id}/cancel`
- `POST /api/harness/runs/{run_id}/resume`

公开事件包括运行开始、阶段变化、工具开始/完成/失败/阻止、Artifact、助手消息、等待输入、完成、失败和取消。事件不包含模型思维链、完整 Prompt、密钥或未经脱敏的工具参数。

## 6. 数据隔离

Harness 项目使用自己的 `backend/data/trip_planner.db` 和上传目录。匿名浏览器持有高熵设备能力标识，所有会话、Run、事件、附件和记忆接口都通过 `X-Device-ID` 校验归属；不匹配时统一返回 404，避免枚举资源。旧版无归属会话不会出现在新设备列表，可由本机管理员使用 `python -m app.claim_conversation <conversation-id> <device-id>` 显式认领，HTTP API 不提供认领能力。

模型缓存及 Qdrant 继续读取 `/disk/yaningtian/trip-planner`，因此不复制大体积数据。环境变量文件、数据库、依赖目录和构建产物均被 `.gitignore` 排除。设备标识是匿名原型的能力边界，不等价于正式账号认证。

## 7. 验证

```bash
cd backend
pytest -q

cd ../frontend
npm test
npm run build
```

真实外部服务 smoke test 需要在 `backend/.env` 配置 LLM、高德、飞猪和 Qdrant。标准单元测试全部使用假模型或服务，不产生真实费用。
