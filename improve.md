这个项目的定位很清晰：一个“AI 生成旅行计划 + 地图信息增强 + 可视化编辑与导出”的全栈原型。核心路径是用户填写需求，后端调用多个专业 Agent 获取景点、天气、酒店信息，再由规划 Agent 生成结构化行程，前端以地图、每日安排、预算和导出功能展示结果。

```text
Vue 表单
  │ POST /api/trip/plan
  ▼
FastAPI Trip API
  ▼
MultiAgentTripPlanner
  ├─ 景点 Agent ─┐
  ├─ 天气 Agent ─┼─ MCP / amap-mcp-server / 高德
  ├─ 酒店 Agent ─┘
  └─ 规划 Agent ── LLM → TripPlan JSON
  ▼
Vue 结果页
  ├─ 高德 JS 地图
  ├─ Unsplash 景点图
  ├─ 行程编辑
  └─ 图片 / PDF 导出
```

## 组成与设计思路

- 前端：Vue 3、TypeScript、Vite、Ant Design Vue。首页收集城市、日期、交通、住宿、偏好及自由文本；结果页按天展示景点、餐饮、酒店、天气、预算，支持调整景点顺序、删除景点，并用 `sessionStorage` 暂存结果。见 [Home.vue](/home/yaningtian/works/travel/trip-planner/frontend/src/views/Home.vue:214)、[Result.vue](/home/yaningtian/works/travel/trip-planner/frontend/src/views/Result.vue:311)。

- 后端：FastAPI 将功能分为 `trip`、`map`、`poi` 路由；Pydantic 模型统一约束请求和 `TripPlan` 响应数据。见 [main.py](/home/yaningtian/works/travel/trip-planner/backend/app/api/main.py:20)、[schemas.py](/home/yaningtian/works/travel/trip-planner/backend/app/models/schemas.py:10)。

- Agent 层：名义上是“多 Agent 协作”。景点、天气、酒店三个 Agent 通过提示词调用高德 MCP 工具；规划 Agent 接收三者文本结果后输出符合 `TripPlan` 的 JSON。见 [trip_planner_agent.py](/home/yaningtian/works/travel/trip-planner/backend/app/agents/trip_planner_agent.py:158)。

- 外部集成：项目内置轻量 LLM、Agent 与 MCP 运行时；LLM 走 OpenAI Chat Completions 兼容接口，高德通过 `uvx amap-mcp-server` 的 stdio MCP 协议调用，Unsplash 用于补充景点图片。

## 当前实现与设计目标的差距

项目的界面与数据模型较完整，但后端的“实时可信旅行规划”仍是原型实现，主要体现在：

- 真正的“多 Agent”是串行调用，不是并行协作；一次请求的耗时是多个 LLM / MCP 调用耗时之和。
- MCP 工具每次调用都会启动一个新的 `uvx amap-mcp-server` 子进程，请求结束马上终止；成本和延迟都较高。
- `AmapService` 的 POI、天气、路线接口调用后仍标记了 `TODO`，并返回空列表或空对象；这些独立 API 目前没有完成真实结果解析。见 [amap_service.py](/home/yaningtian/works/travel/trip-planner/backend/app/services/amap_service.py:55)。
- LLM 最终 JSON 通过字符串截取与 `json.loads` 解析，容易受模型输出格式影响；失败后会返回带有虚构景点和固定北京坐标的兜底行程，可能让用户误把失败结果当成真实推荐。见 [trip_planner_agent.py](/home/yaningtian/works/travel/trip-planner/backend/app/agents/trip_planner_agent.py:275)。
- `async` 路由内实际运行的是同步 LLM、子进程和网络调用，负载上来会阻塞事件循环。
- 前端图片请求硬编码 `http://localhost:8000`，绕过了 `VITE_API_BASE_URL` 和 Vite 代理，也正是本机跨域问题容易反复出现的地方。见 [Result.vue](/home/yaningtian/works/travel/trip-planner/frontend/src/views/Result.vue:435)。
- 目前没有测试目录、持续集成、容器化或持久化层；计划只能保存在当前浏览器会话中。
- `UnsplashService` 使用了 `requests`，但 [requirements.txt](/home/yaningtian/works/travel/trip-planner/backend/requirements.txt:1) 未显式声明它，干净环境可能启动后才暴露依赖错误。

## 优化建议

优先级最高的是让“真实数据、失败处理、跨域配置”可控：

1. 统一 API 地址与 CORS。前端全部通过 `apiClient` 请求，不要在结果页硬编码 `localhost:8000`；开发阶段优先使用 Vite `/api` 代理，后端 CORS 白名单从环境变量加载实际 Origin。

2. 把高德 MCP 返回值解析为强类型数据。实现 POI、天气、路线的解析器，保留原始响应与错误码；把 Agent 收集到的结构化数据传给规划器，而不是把长文本拼进 Prompt。

3. 改造生成流程。景点、天气、酒店可以并行执行；将同步外部调用移至线程池或改为异步客户端；复用或长期维护 MCP 连接，避免每次工具调用重新拉起 `uvx`。

4. 用结构化输出替代“提取 JSON”。为 LLM 输出加 JSON Schema / Pydantic 校验、重试与修复机制；生成失败时返回明确的降级状态，不应静默生成看似真实的虚构地点、坐标和预算。

5. 完善行程约束。服务端校验开始/结束日期与 `travel_days` 一致性；根据真实路线时间、营业时间、票价、预算和酒店位置验证可行性，再生成每日安排。

第二阶段可提升产品完整度：

- 建立计划、用户偏好、生成任务和外部调用日志的持久化；结果页使用计划 ID，而非仅依赖 `sessionStorage`。
- 对图片、POI、天气结果加缓存与限流；图片失败时继续使用占位图，但向用户明确数据来源。
- 前端编辑后重新计算路线、总耗时和预算，而不是仅调整显示顺序。
- 为核心链路补单元测试与集成测试：CORS 预检、请求模型、MCP 解析、LLM JSON 校验、计划生成失败、前端 API 地址配置。
- 补齐依赖声明与部署资产，例如 `requests`、环境变量示例、Dockerfile / Compose、健康检查和结构化日志。

我会把它定义为：**产品交互完成度较高、智能规划和外部数据层仍需工程化的旅行规划原型**。
