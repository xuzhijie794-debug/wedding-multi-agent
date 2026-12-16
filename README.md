# 💒 婚礼 Multi-Agent 策划助手

一个基于 **LangChain 1.x + LangGraph** 的多智能体婚礼策划系统：一个协调员 agent 收集用户需求，然后把任务委派给航班、场地、播放列表三个专家 agent，最终汇总出完整的婚礼方案。

**全链路本地运行**：大脑是 Ollama 本地模型（qwen3.5:4b），不花一分钱 API 费；外挂工具走真实网络（kiwi 航班、Tavily 搜索）和本地数据库（Chinook.db）。

## 架构

```
浏览器（marry-ai 前端，:3000）
        │  Deployment URL + Graph ID
        ▼
LangGraph 服务器（langgraph dev，:2024，按 thread 持久化）
        │
        ▼
┌─────────────── 协调员 coordinator（唯一跟用户对话）───────────────┐
│  update_state 工具 → 把 origin/destination/guest_count/genre 写入图状态 │
│  状态齐了 → 委派三个「agent 当工具」：                              │
│     ├─ search_flights   → travel_agent   → kiwi MCP（真实航班）      │
│     ├─ search_venues    → venue_agent    → Tavily（联网搜场地）      │
│     └─ suggest_playlist → playlist_agent → Chinook.db（SQL 查歌单）  │
└──────────────────────────────────────────────────────────────────┘
```

本项目展示的核心模式：

- **Supervisor / agent-as-tool**：三个专家各自是完整的 `create_agent`（有自己的模型、工具、提示词），但被 `@tool` 包成协调员的普通工具，专家永远不见用户
- **工具改图状态**：`update_state` 返回 `Command(update={...})` 直接写入 LangGraph 状态，而不是只"回话"
- **MCP 双传输**：kiwi 走 http、mcp-server-time 走 stdio（uvx 拉起），统一变成 LangChain 工具

## 目录结构

```
├── Multi Agent.py              # 终端版（与网页版逻辑相同，直接 python 运行）
├── app/agents/wedding_agent.py # 网页版图入口（langgraph dev 加载）
├── resources/Chinook.db        # 播放列表数据（Chinook 官方示例库）
├── marry-ai/                   # 前端（LangChain agent-chat-ui 婚礼主题版）
├── 婚礼Agent学习指南.md          # 逐段代码解读 + 5 个动手实验
├── langgraph.json              # 图注册
├── pyproject.toml
└── .env.example                # 环境变量模板（复制为 .env 填入自己的密钥）
```

## 快速开始

### 0. 前置条件

- Python ≥ 3.10（建议独立虚拟环境）
- [Ollama](https://ollama.com) 已安装并运行：`ollama pull qwen3.5:4b`
- Node.js ≥ 18（仅网页版前端需要）
- 一个 [Tavily](https://tavily.com) 免费 API key（场地搜索用）

### 1. 安装

```bash
git clone https://github.com/xuzhijie794-debug/wedding-multi-agent.git
cd wedding-multi-agent

# Python 依赖
uv venv && uv pip install -e .
# 或 pip install -e .

# 前端依赖
cd marry-ai && npm install -g pnpm && pnpm install && cd ..
```

### 2. 配置密钥

```bash
cp .env.example .env
# 编辑 .env，填入 TAVILY_API_KEY，确认 OLLAMA_BASE_URL
```

### 3a. 终端版（最简单）

```bash
python "Multi Agent.py"
```

### 3b. 网页版（完整体验）

```bash
# 终端 1：起后端（Windows GBK 环境记得 PYTHONUTF8=1）
langgraph dev --port 2024

# 终端 2：起前端
cd marry-ai && pnpm dev
```

浏览器打开 http://localhost:3000，填入：

| 字段 | 值 |
|------|----|
| Deployment URL | `http://127.0.0.1:2024` |
| Assistant / Graph ID | `wedding_agent` |
| LangSmith API Key | 留空 |

然后就可以对话了，例如：**“下周三在深圳办婚礼，20 位宾客，从广州出发，想要流行乐风格”**。

## 踩坑实录（都是真实修过的问题）

| 坑 | 现象 | 修法 |
|----|------|------|
| 小上下文 + 大工具 schema | `XML syntax error`（工具调用被截断）| 模型加 `num_ctx=16384` |
| 并行工具调用竞态 | `KeyError: 'destination'`（update_state 和委派工具同批执行，状态未写入）| 工具内 `.get()` + 缺失时返回引导信息 |
| 小模型随机输出坏格式 | 偶发 `ResponseError` | agent 调用处包 3 次自动重试 |
| TypedDict 无默认值 | 状态键不存在 | 同上，别裸取 `state["key"]` |
| Windows GBK | curl/服务器读中文报编码错 | `PYTHONUTF8=1` |

详见 [婚礼Agent学习指南.md](婚礼Agent学习指南.md)。

## 致谢

- 架构与课程思路来自 [LangChain Academy](https://academy.langchain.com) 多智能体课程
- 前端基于 [langchain-ai/agent-chat-ui](https://github.com/langchain-ai/agent-chat-ui) 定制
- 音乐数据来自 [Chinook](https://github.com/lerocha/chinook-database) 示例数据库

仅作学习交流用途。
