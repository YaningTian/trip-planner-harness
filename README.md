# Trip Planner Agent Harness 🌍✈️

支持连续对话、真实地图数据与个性化行程编排的旅行规划应用。本副本在原有 Grounded Planning 上增加了持久化 Agent Harness：模型选择工具，Harness 负责权限、预算、事件、取消、恢复和最终校验。

下面是 2026-12-17 在浏览器中实际发起杭州两日游规划的录屏，约 3 倍速播放。任务完成后生成了行程卡片；本次知识库不可用，界面如实显示降级，天气和价格没有被编造。

[观看完整旅行规划录屏（MP4）](docs/assets/trip-planning-run.mp4)

[![旅行规划运行录屏预览](docs/assets/trip-planning-preview.gif)](docs/assets/trip-planning-run.mp4)

下图根据一次真实服务评测的 `product_eval` 报告生成，展示 2026-11-24 的运行结果。150 条项目任务全部完成，最终通过 140 条。它是评测结果图，不是前端实时运行截图；图片可通过 [绘图脚本](docs/evals/render_product_result.py)和对应的本地 `report.json` 复现。

![Agent Harness 真实服务评测运行结果](docs/assets/agent-product-evaluation.png)

Harness 的运行模型、API、状态机和安全边界见 [Harness 架构说明](docs/HARNESS_ARCHITECTURE.md)。

完整的系统架构、RAG、来源模型与可靠性设计见 [技术介绍](docs/TECHNICAL_OVERVIEW.md)。

按项目实现和开发过程整理的技术文档见 [项目技术文档](docs/PROJECT_TECHNICAL_DOCUMENTATION.md)。

## ✨ 功能特点

- 🤖 **AI驱动的旅行规划**: 根据真实检索结果智能生成详细的多日旅程
- 🔎 **可追溯生成**: LLM 只能选择高德候选 POI，服务端回填真实坐标并展示资料来源
- 📚 **规划级 RAG**: BGE-M3 + Qdrant + Reranker 的稳定知识会同时进入表单与对话规划
- 💬 **持续旅行对话**: 匿名会话可恢复，支持追问、修改现有行程与查看最近会话
- 🧠 **长上下文记忆**: SQLite 保留完整历史，并用“摘要 + 当前计划 + 最近消息”控制模型上下文
- 🗺️ **高德地图集成**: 通过MCP协议接入高德地图服务,支持景点搜索、路线规划、天气查询
- 🚄 **门到门出行推荐**: 飞猪搜索航班、火车、酒店、景点与旅行商品，高德补齐首末段和市内路线
- 🧭 **逐日路线时间轴**: 每天按酒店、景点和当晚住宿的真实顺序展示高德路线，超时会明确降级而不阻塞计划
- 📖 **逐景点攻略**: 每个景点提供摘要和可展开攻略；可靠资料带可追溯来源，资料不足时显著标记为 AI 通用建议
- 🧠 **智能工具调用**: Agent自动调用高德地图MCP工具,获取实时POI、路线和天气信息
- 🎨 **现代化前端**: Vue3 + TypeScript + Vite,响应式设计,流畅的用户体验
- 📱 **完整功能**: 包含住宿、交通、餐饮和景点游览时间推荐

## 🏗️ 技术栈

### 后端
- **运行时**: 项目内置轻量 Agent、LLM 客户端与 MCP 工具运行时
- **API**: FastAPI
- **MCP工具**: amap-mcp-server (高德地图)
- **旅行商品**: FlyAI CLI（飞猪官方搜索与预订跳转）
- **LLM**: 支持多种LLM提供商(OpenAI, DeepSeek等)

### 前端
- **框架**: Vue 3 + TypeScript
- **构建工具**: Vite
- **UI组件库**: Ant Design Vue
- **地图服务**: 高德地图 JavaScript API
- **HTTP客户端**: Axios

## 📁 项目结构

```
trip-planner-harness/
├── backend/                    # 后端服务
│   ├── app/
│   │   ├── agents/            # Agent实现
│   │   │   └── trip_planner_agent.py
│   │   ├── api/               # FastAPI路由
│   │   │   ├── main.py
│   │   │   └── routes/
│   │   │       ├── trip.py
│   │   │       └── map.py
│   │   ├── services/          # 服务层
│   │   │   ├── amap_service.py
│   │   │   └── llm_service.py
│   │   ├── harness/           # Run、工具注册、策略、检查点与双协议运行时
│   │   ├── models/            # 数据模型
│   │   │   └── schemas.py
│   │   └── config.py          # 配置管理
│   ├── requirements.txt
│   ├── .env.example
│   └── .gitignore
├── frontend/                   # 前端应用
│   ├── src/
│   │   ├── components/        # Vue组件
│   │   ├── services/          # API服务
│   │   ├── types/             # TypeScript类型
│   │   └── views/             # 页面视图
│   ├── package.json
│   └── vite.config.ts
└── README.md
```

## 🚀 快速开始

### 前提条件

- Python 3.10+
- Node.js 18+
- 高德地图API密钥 (Web服务API和Web端(JS API))
- 飞猪 AI 开放平台 API Key
- LLM API密钥 (OpenAI/DeepSeek等)

### 后端安装

1. 进入后端目录
```bash
cd backend
```

2. 创建虚拟环境
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

3. 安装依赖
```bash
pip install -r requirements.lock

# 安装项目锁定的飞猪 CLI 运行时
cd flyai
npm ci
cd ..
```

4. 配置环境变量
```bash
cp .env.example .env
# 编辑.env文件,填入你的API密钥
```

其中 `AMAP_WEB_SERVICE_KEY` 必须是在高德开放平台创建的“Web 服务”应用 Key，供天气、POI 和酒店查询使用；它不能使用前端地图的 `VITE_AMAP_WEB_JS_KEY`。若接口返回 `USERKEY_PLAT_NOMATCH`，请在高德控制台创建或启用 Web 服务 Key 后替换该变量。

LLM 请求默认对 TLS EOF、连接重置、超时、HTTP 429 和 5xx 额外重试 2 次，并在 TLS 连接异常后重建连接池。可通过 `LLM_RETRY_COUNT` 设置为 0–5；全部重试失败时页面只显示脱敏错误，并允许从原 Run 继续重试。

接驳路线默认使用 3 个长期高德 MCP 会话并发查询，单次调用超时 10 秒，整个接驳阶段最多等待 30 秒。可通过 `AMAP_MCP_TIMEOUT_SECONDS`、`AMAP_ROUTE_STAGE_TIMEOUT_SECONDS` 和 `AMAP_ROUTE_MAX_CONCURRENCY` 调整；超时后会保留飞猪真实结果并将缺失路线标记为降级，不会无限等待或生成虚假路线。

统一出行推荐还需要 `FLYAI_API_KEY`。后端只把它传给项目本地、锁定版本的 FlyAI 子进程，不运行 `flyai config set`，也不会把密钥放进命令行或响应。CLI 必须通过上面的 `npm ci` 预装，运行期间不会临时下载依赖。

对话中的票务查询会分别询问去程和返程时段，并通过飞猪独立搜索两个方向的具体航班或车次。可以回答“上午 / 下午 / 晚上 / 不限”或 `HH:MM-HH:MM`；往返卡片中的两个链接需要分别确认实时价格和余量。仅输入月日时，系统按中国标准时间解释为当前年份；如果该日期已经过去，会要求用户明确修正，不会擅自顺延到下一年。酒店晚数按入住日至返程日计算，返程日不会重复安排酒店。

若运行环境设置了 `HTTP_PROXY` 或 `HTTPS_PROXY`，后端会为 FlyAI 的 Node 子进程自动启用环境代理。`NO_PROXY` 应填写逗号分隔的直连主机（例如 `localhost,127.0.0.1`），不能填写代理 URL。DNS 或代理连接失败会返回 `FLIGGY_NETWORK_ERROR`，不会再误报为没有可用班次。

后端会对 MCP 错误中的 Key、Token 和鉴权查询参数脱敏；如果密钥曾出现在旧源码、终端共享记录或服务日志中，仍应在对应服务商控制台轮换。

5. 启动后端服务
```bash
uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8010
```

### 前端安装

1. 进入前端目录
```bash
cd frontend
```

2. 安装依赖
```bash
npm ci
```

3. 配置环境变量
```bash
# 创建.env文件, 填入高德地图Web API Key 和 Web端JS API Key
cp .env.example .env
```

4. 启动开发服务器
```bash
npm run dev
```

5. 打开浏览器访问 `http://localhost:5176`

共享机器上的 `5173`、`5174` 已可能被其他 Vite 应用占用，本项目默认固定使用
`5176` 且禁止自动换端口。需要覆盖时可设置 `VITE_DEV_PORT`。

### 本地 API 与跨域

开发环境默认使用 Vite 的 `/api` 代理，因此前端不需要填写 `VITE_API_BASE_URL`。如前后端分开部署，设置该变量为后端地址，并将对应前端 Origin 加入后端 `CORS_ORIGINS`。后端默认也允许 `localhost` 和 `127.0.0.1` 的 Vite 常用端口。

### Agent Harness 运行接口

首页使用持久化 Run，而不是把一次 HTTP 连接当作任务本身：

- `POST /api/harness/conversations/{id}/runs`：创建后台 Agent Run；
- `GET /api/harness/runs/{run_id}`：读取状态、预算和 Artifact；
- `GET /api/harness/runs/{run_id}/events?after={seq}`：订阅或补读 SSE；
- `POST /api/harness/runs/{run_id}/cancel`：请求取消；
- `POST /api/harness/runs/{run_id}/resume`：恢复中断或等待输入的 Run。

会话、Run、事件、附件和记忆属于匿名设备私有资源，前端统一发送 `X-Device-ID`。自行调用 API 时也必须携带同一高熵设备标识；知道其他会话或 Run ID 不能绕过归属检查。升级前创建的无归属会话默认隐藏，可在后端目录显式执行 `python -m app.claim_conversation <conversation-id> <device-id>` 认领。

工具、状态机、双协议和安全约束见 [Harness 架构说明](docs/HARNESS_ARCHITECTURE.md)。以下无会话接口作为领域调试与兼容入口保留。

`POST /api/trip/plan/stream` 接收与 `/api/trip/plan` 相同的 JSON 请求，并返回 `text/event-stream`：

- `status`：用户可见阶段进度，包含 `stage`、`message`、`state` 和 `elapsed_ms`；
- `result`：完整的 `TripPlanResponse`；
- `error`：可重试的结构化错误。

Harness 事件会显示理解需求、工具调用、知识检索、景点餐饮、天气住宿、行程编排、校验和保存过程。后端会并行检索 RAG 与四类高德数据，并对已校验的 POI/酒店结果缓存 15 分钟、天气缓存 5 分钟；SSE 空闲时发送 heartbeat。首次加载本地 BGE 模型可能较慢，界面会明确显示模型加载阶段，后续请求会复用模型、MCP 会话和 LLM HTTP 连接。

行程生成还会追加 `guides`（整理逐景点攻略）和 `day_routes`（计算每日路线）阶段。攻略仅接受服务端已检索并校验的来源 ID；没有可靠资料时只给出带醒目标识的通用建议，开放时间、预约和票价会要求通过官方渠道确认。每日路线复用高德并发池、缓存和 30 秒阶段截止时间，失败的路线段仍会保留节点与导航入口。

Harness 内部复用同一套 Grounded Planning 能力；`POST /api/trip/plan` 保持为无会话调试入口。

### 验证

```bash
cd backend
pip install -r requirements.lock
pytest -q

cd ../frontend
npm run build
```

真实端到端验证需要在 `backend/.env` 配置有效的 `AMAP_WEB_SERVICE_KEY`、`FLYAI_API_KEY` 和 `LLM_API_KEY`；请勿提交该文件。

### 飞猪 + 高德统一出行推荐

`POST /api/travel/recommendations` 接收结构化出发地、目的地、日期、人数和偏好，返回省钱、均衡、省时三张推荐卡。Harness 的 `recommend_travel` 工具也会产生推荐 Artifact，并把结果保存在助手消息的 `metadata`，刷新页面仍可恢复。

- 飞猪负责航班、火车、酒店、景点和旅行商品的实时搜索及 HTTPS 预订跳转；
- 高德负责出发地址到机场/车站、到达枢纽到酒店以及酒店到景点的路线；
- 只有城市时仍可比较城际交通；提供详细地址或主动授权浏览器定位后才计算第一程；
- 国内航班默认加入 120 分钟值机缓冲，火车加入 45 分钟候乘缓冲，并在卡片中明确展示；
- 缺少价格时显示“价格以详情页为准”，不会伪造价格，也不会把不完整价格结果宣称为最便宜；
- 本站只提供搜索、比较和跳转，不处理订单、实名或支付。

示例请求：

```json
{
  "origin": {"text": "北京市朝阳区望京", "city": "北京"},
  "destination": "杭州",
  "departure_date": "2026-11-01",
  "return_date": "2026-11-03",
  "adults": 1,
  "children": 0,
  "preferences": {
    "intercity_modes": ["flight", "train"],
    "direct_only": false,
    "hotel_stars": [4],
    "interests": ["博物馆", "历史文化"]
  }
}
```

### 持续对话与 Run

前端默认使用 `/api/harness`。浏览器只保存随机会话 ID；服务端将对话、计划版本、Run、事件、工具调用和检查点保存在 `backend/data/trip_planner.db`（已被 Git 忽略）。
如需将数据放到持久化卷，可在后端 `.env` 设置 `CONVERSATION_DB_PATH`。

- `POST /api/harness/conversations`：创建会话；
- `GET /api/harness/conversations`、`GET /api/harness/conversations/{id}`：读取会话、计划和最近 Run；
- `DELETE /api/harness/conversations/{id}`：删除会话及其 Run；
- `POST /api/harness/conversations/{id}/runs`：发送用户文本并创建可恢复任务。

新接口持久化 `run_started`、`phase_changed`、脱敏工具事件、`artifact_ready`、`assistant_message` 和终态事件。它不输出模型提示、思维链、完整工具参数或密钥。更改目的地、日期、交通或住宿时会重新检索真实数据；普通追问可沿用当前计划。服务仅提供规划与预订建议，不会代表用户下单或支付。

### RAG 知识库与记忆

RAG 使用固定版本的本机 Qdrant 1.19.2 用户服务，不需要 Docker。旧 embedded 索引只作为迁移回滚副本。数据集、模型、向量和评测产物统一位于 `/disk/yaningtian/trip-planner`：

```bash
cd backend
pip install -r requirements.lock
```

安装服务并从旧 embedded 索引断点迁移：

```bash
python -m app.data_pipeline --root /disk/yaningtian/trip-planner qdrant-install
systemctl --user daemon-reload
systemctl --user enable --now trip-planner-qdrant.service
# 只读检查连接、别名目标和点数；异常时会输出恢复命令
python -m app.data_pipeline --root /disk/yaningtian/trip-planner qdrant-status
python -m app.data_pipeline --root /disk/yaningtian/trip-planner qdrant-migrate \
  --source-collection travel_knowledge --target-url http://127.0.0.1:6333
# 为既有 TP-RAG 向量补齐 source_list/source_query；只更新 payload，不重算向量
python -m app.data_pipeline --root /disk/yaningtian/trip-planner qdrant-enrich-tp

# 构建分层检索影子集合：复用 v3 子分块向量，只生成轨迹父级摘要向量
# 可用 CUDA_VISIBLE_DEVICES 限制离线任务实际使用的 GPU；构建可断点续跑
CUDA_VISIBLE_DEVICES=0 RAG_MAX_GPUS=1 python -m app.data_pipeline \
  --root /disk/yaningtian/trip-planner qdrant-v4-build \
  --source-collection travel_knowledge_v3 --target-collection travel_knowledge_v4
```

BGE embedding 与 reranker 模型可缓存到大容量数据盘，避免占用系统盘。在 `backend/.env` 中配置：

```bash
TRAVEL_DATA_ROOT=/disk/yaningtian/trip-planner
QDRANT_PATH=/disk/yaningtian/trip-planner/qdrant
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION=travel_knowledge_current
QDRANT_EXPECTED_COLLECTION=travel_knowledge_v4
RAG_MODEL_CACHE_DIR=/disk/yaningtian/trip-planner/models
RAG_EMBEDDING_MODEL=/disk/yaningtian/trip-planner/models/bge-m3
RAG_RERANKER_MODEL=/disk/yaningtian/trip-planner/models/bge-reranker-v2-m3
RAG_MIN_RERANK_SCORE=0.05
EVAL_ARTIFACTS_DIR=/disk/yaningtian/trip-planner/evals
HF_HOME=/disk/yaningtian/trip-planner/cache/huggingface
```

`GET /health` 会在 `components.rag` 中返回知识库状态、当前集合、别名目标和点数。Qdrant 不可用时服务整体标记为 `degraded`，高德、飞猪和普通对话仍可使用；页面会显示“知识库未连接”并允许原地重新检测。

历史计划不会在页面刷新时自动产生模型费用。缺少来源攻略时，计划卡片会显示“补全逐景点攻略”；点击后调用 `POST /api/trip/conversations/{id}/plan/guides/stream`，仅为现有真实 POI 检索和生成攻略，并保存为新的计划版本。零命中或知识库离线时不会修改原计划。

目录会在首次导入或检索知识资料、真正加载模型时创建；已有的 Hugging Face 缓存不会被自动移动或删除。

RAG 使用 BGE-M3 dense+sparse 混合召回、RRF 融合和 reranker。实时天气、票价、余票、酒店库存和导航始终走高德/飞猪；离线知识只用于攻略、文化、预约背景、季节和参考路线。全局资料通过 `POST /api/trip/knowledge/documents` 导入，必须携带 `X-Admin-Token` 和许可信息。

#### 三层数据同步

```bash
cd backend

# 查看数据版本、路径和磁盘空间
python -m app.data_pipeline status

# 下载全部固定版本数据；TP-RAG 许可未明确，必须显式确认
python -m app.data_pipeline sync --all --accept-unverified-license

# 生产 RAG 数据规范化与增量建索
python -m app.data_pipeline normalize --all --accept-unverified-license
python -m app.data_pipeline index --all --accept-unverified-license

# 生成 180 条历史基线 + 60 条多相关项金标并运行真实检索评测
python -m app.data_pipeline gold
python -m evals.rag_eval
python -m evals.rag_benchmark --root /disk/yaningtian/trip-planner

# TP-RAG 固定哈希拆分：20% 开发集用于调权和消融，80% 冻结测试集用于门禁
python -m evals.rag_eval --root /disk/yaningtian/trip-planner \
  --collection travel_knowledge_v4 --tp-rag-full --full --confirm-full \
  --split dev --ablations
python -m evals.tune_tp_weights \
  /disk/yaningtian/trip-planner/evals/reports/tp_rag_travel_knowledge_v4_dev_rows.jsonl \
  --output /disk/yaningtian/trip-planner/evals/reports/tp-rag-v4-weight-search.json
python -m evals.rag_eval --root /disk/yaningtian/trip-planner \
  --collection travel_knowledge_v4 --tp-rag-full --full --confirm-full --split test

# v4 的 240 金标、TP 冻结测试和性能门禁连续通过两轮后才允许原子切换
python -m evals.rag_eval --root /disk/yaningtian/trip-planner \
  --collection travel_knowledge_v4
python -m evals.rag_benchmark --root /disk/yaningtian/trip-planner \
  --collection travel_knowledge_v4
python -m app.data_pipeline --root /disk/yaningtian/trip-planner qdrant-v4-switch

# 全量 Agent 评测（ChinaTravel + TP-RAG + Open-Travel，数千次 LLM 请求）
python -m evals.agent_eval --suite all --full --confirm-full

# 产品 Harness 端到端评测：固定 150 条任务，真实调用 LLM、RAG、高德和飞猪
# 成功 checkpoint 会复用；失败 checkpoint 使用同一 run-id 再运行时会被重试。
CUDA_VISIBLE_DEVICES='' python -m dotenv run -- \
  python -m evals.product_eval \
  --cases evals/product_cases_150.jsonl --run-id product-150-vN --confirm-live
```

v4 构建期间线上别名始终指向 v3；切换命令会检查连续两轮 TP 冻结测试、240 金标和热态性能报告，未通过会拒绝切换。只有两层检索门禁均通过时，才运行成本更高的 Agent 全量评测。逐例原文和 checkpoint 只写入 `/disk`；仓库中的 `docs/evals/` 仅保存脱敏汇总。

当前固定版本规范化得到 China Travel Kit 64 条、5A 景区 373 条、TP-RAG 去重知识 38,289 条；TP-RAG 原始包包含 2,348 条查询。TP-RAG 原始数据、规范化全文、Qdrant 向量和模型输出均不进入 Git。TP-RAG 来源卡会显示“许可未确认，仅作参考”。

Agent 评测结束后，ChinaTravel 会直接调用随固定代码版本下载的官方 schema、常识、硬约束和偏好评测器；Open-Travel 因未发布可执行 scorer，使用参考工具序列重合度与回答完成率，并明确标注为代理指标。使用相同 `--run-id` 可从逐例 checkpoint 继续，不会重复消耗已完成用例的模型调用。

`product_eval` 复用生产 `HarnessRuntime`，报告覆盖率、任务成功率及 Wilson 95% 区间、工具 precision/recall、必需工具成功率、计划 schema/硬约束/POI grounding/预算完整性、知识证据与引用可追溯率，以及端到端 P50/P95 延迟。只有覆盖率为 100% 的脱敏汇总才可用作简历或发布指标；逐例模型输出始终留在 `/disk`。

## 📝 使用指南

1. 在首页填写旅行信息:
   - 目的地城市
   - 旅行日期和天数
   - 交通方式偏好
   - 住宿偏好
   - 旅行风格标签

2. 点击"生成旅行计划"按钮

3. 系统将:
   - 调用旅行规划服务生成初步计划
   - Agent自动调用高德地图MCP工具搜索景点
   - Agent获取天气信息和路线规划
   - 整合所有信息生成完整行程

4. 查看结果:
   - 每日详细行程
   - 景点信息与地图标记
   - 交通路线规划
   - 天气预报
   - 餐饮推荐

## 🔧 核心实现

### MCP工具调用

Agent可以自动调用以下高德地图MCP工具:
- `maps_text_search`: 搜索景点POI
- `maps_weather`: 查询天气
- `maps_direction_walking_by_address`: 步行路线规划
- `maps_direction_driving_by_address`: 驾车路线规划
- `maps_direction_transit_integrated_by_address`: 公共交通路线规划

## 📄 API文档

启动后端服务后，访问 `http://localhost:8010/docs` 查看完整的 API 文档。

主要端点:
- `POST /api/trip/plan` - 生成旅行计划
- `POST /api/travel/recommendations` - 生成飞猪 + 高德门到门推荐
- `GET /api/map/poi` - 搜索POI
- `GET /api/map/weather` - 查询天气
- `POST /api/map/route` - 规划路线

## 🤝 贡献指南

欢迎提交Pull Request或Issue!

## 📜 开源协议

CC BY-NC-SA 4.0

## 🙏 致谢

- [高德地图开放平台](https://lbs.amap.com/) - 地图服务
- [amap-mcp-server](https://github.com/sugarforever/amap-mcp-server) - 高德地图MCP服务器

---

**Trip Planner Agent Harness** - 让旅行计划可追踪、可恢复、可校验 🌈

