首次运行先按 README 安装后端、前端和 FlyAI 依赖。Qdrant 与原项目共享 `/disk/yaningtian/trip-planner` 下的知识索引。

### 1. 启动后端

打开第一个终端：

```bash
cd /home/yaningtian/works/travel/trip-planner-harness/backend
source venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python run.py
```

后端地址：

```text
http://localhost:8010
```

接口文档：

```text
http://localhost:8010/docs
```

若不想使用 GPU：

```bash
cd /home/yaningtian/works/travel/trip-planner-harness/backend
source venv/bin/activate
CUDA_VISIBLE_DEVICES="" RAG_MAX_GPUS=0 python run.py
```

首次规划会加载 BGE 模型，速度可能较慢；后续请求会复用模型。

### 2. 启动前端

打开第二个终端：

```bash
cd /home/yaningtian/works/travel/trip-planner-harness/frontend
npm run dev
```

浏览器访问：

```text
http://localhost:5176
```

开发环境通过 Vite 自动将 `/api` 代理到 `http://localhost:8010`，浏览器访问 `http://localhost:5176`。

### 3. 检查 Qdrant

如果本机 Qdrant 尚未启动，执行：

```bash
systemctl --user start trip-planner-qdrant.service
systemctl --user status trip-planner-qdrant.service
```

确认服务：

```bash
curl --noproxy 127.0.0.1 http://127.0.0.1:6333/
```

应返回 Qdrant 版本 `1.19.2`。

### 4. 必要配置

项目已有以下配置文件：

- `backend/.env`
- `frontend/.env`

后端至少需要有效的：

```dotenv
LLM_API_KEY=...
LLM_MODEL_ID=deepseek-flash
AMAP_WEB_SERVICE_KEY=...
FLYAI_API_KEY=...

QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION=travel_knowledge_current
```

前端需要：

```dotenv
VITE_API_BASE_URL=
VITE_AMAP_WEB_KEY=...
VITE_AMAP_WEB_JS_KEY=...
```

其中当前 DeepSeek 账户此前返回过 `402 Payment Required`。如果未恢复 API 额度，应用可以启动，但涉及 LLM 的行程生成会失败；高德 Key 必须是“Web 服务 Key”，不能使用前端 JS Key。
