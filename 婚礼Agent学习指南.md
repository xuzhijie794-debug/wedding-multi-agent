# 婚礼 Multi-Agent 项目学习指南

> 配套文件：`Multi Agent.py`（终端版）、`app/agents/wedding_agent.py`（网页版，逻辑相同）
> 运行方式：终端版见文末；网页版 = `langgraph dev`（langgraphy 环境，2024 端口）+ `marry-ai`（3000 端口）

## 0. 这个项目在课程里的位置

- 第 2 章（LangChain 入门）：模型、消息、工具 → 本项目的砖头
- 第 3 章（LangChain 高级）：agent 循环、MCP、SQL → 本项目的骨架
- 第 5 章（LangGraph）：状态图、持久化 → 本项目的地基
- **本项目 = 三章知识的综合应用**：一个 supervisor 多 agent 系统 + MCP + SQL + 网页前端

## 1. 三层架构（谁负责什么）

| 层 | 位置 | 职责 | 不负责 |
|----|------|------|--------|
| 前端壳 | `marry-ai/` (Next.js, 3000) | 收消息、显示流式回复和工具调用 | 任何智能 |
| API 服务器 | `langgraph dev` (2024) | 把图暴露成 HTTP API、按 thread_id 持久化 | agent 逻辑 |
| 大脑 | `app/agents/wedding_agent.py` | 协调员 + 3 个专家 agent + 工具 | 显示 |

关键认知：**marry-ai 是通用遥控器**，它跟我们的代码零耦合，全靠运行时填的
`Deployment URL + Graph ID (wedding_agent)` 建立连接。

## 2. 核心代码逐段解读（对照 wedding_agent.py）

### 2.1 MCP 客户端 —— 外部能力变工具
```python
client = MultiServerMCPClient({
    "travel_server": {"transport": "http",  "url": "https://mcp.kiwi.com"},
    "time":          {"transport": "stdio", "command": "uvx", "args": [...]},
})
tools = _run_async(client.get_tools())
```
- 两种传输：`http`（远程服务，直接连）和 `stdio`（本地起子进程，靠 uvx 拉包）
- `get_tools()` 把 MCP 服务器的工具**翻译成 LangChain tool**，agent 就能像调普通函数一样调它们
- 本版本适配器"每次工具调用新建会话"，所以拉一次工具列表就够

### 2.2 模型
```python
model = init_chat_model(model="qwen3.5:4b", model_provider="ollama",
                        api_key=..., base_url=..., num_ctx=16384)
```
- `init_chat_model` 是统一入口：换 provider 只改参数（openai/智谱/ollama）
- `num_ctx=16384` 的教训：kiwi 的 search-flight 工具 schema 有 10KB，
  默认上下文装不下 → 工具调用 XML 被截断 → `XML syntax error`

### 2.3 三个专家 agent（本质都是同一个配方）
```python
travel_agent = create_agent(model=model, tools=[kiwi工具], system_prompt="...")
venue_agent  = create_agent(model=model, tools=[web_search], system_prompt="...")
playlist_agent = create_agent(model=model, tools=[query_playlist_db], system_prompt="...")
```
配方 = **模型 + 工具 + 提示词**。`create_agent` 内部是一个"思考→调工具→看结果→再思考"的循环图。
三个 agent 的差别只在工具和提示词——这就是"专家"的本质：**给同一个大脑不同的说明书和器械**。

### 2.4 状态（多 agent 的共享记事本）
```python
class WeddingState(AgentState):   # AgentState 里已有 messages
    origin: str
    destination: str
    guest_count: str
    genre: str
```
- TypedDict：**没写入的键就不存在**（没有默认值！），所以工具里读状态必须 `.get()`
- 协调员的每个工具都能通过 `runtime.state` 读到这个记事本

### 2.5 update_state —— 工具直接改图状态（本项目的点睛之笔）
```python
@tool
def update_state(origin, destination, guest_count, genre, runtime: ToolRuntime) -> str:
    return Command(update={"origin": origin, ..., 
        "messages": [ToolMessage("Successfully updated state", 
                                 tool_call_id=runtime.tool_call_id)]})
```
- 普通工具只能"返回数据给模型看"；返回 `Command(update={...})` 的工具能**直接改图状态**
- 必须附带 ToolMessage 且带对 `tool_call_id`，否则图会报"工具调用没有回复"
- `ToolRuntime` 参数是注入的：能拿到 `runtime.state`（当前状态）和 `runtime.tool_call_id`

### 2.6 agent 当工具用（supervisor 模式的实现）
```python
@tool
async def search_flights(runtime: ToolRuntime) -> str:
    origin = runtime.state.get("origin")          # 从记事本读
    if not origin: return "请先调用 update_state…"  # 竞态兜底
    response = await travel_agent.ainvoke(...)     # 子 agent 是完整 agent！
    return response['messages'][-1].content        # 只把最终话回给协调员
```
- 协调员眼里 `search_flights` 只是个普通工具，不知道背后是整个 agent
- 子 agent 拿到的是**独立对话**（只有一条 HumanMessage），它的中间工具调用协调员看不见
- 协调员自己：
```python
agent = create_agent(model=model,
    tools=[search_flights, search_venues, suggest_playlist, update_state],
    state_schema=WeddingState,   # 用扩展状态
    system_prompt="…先 update_state 再委派…")
```

## 3. 实战中踩过的四个坑（每个都是知识点）

| 坑 | 现象 | 根因 | 修法 |
|----|------|------|------|
| `await` 写在模块顶层 | SyntaxError | await 只能在 async 函数里 | `asyncio.run(coro)` |
| 工具调用 XML 截断 | `XML syntax error` | 大 schema + 小 num_ctx | `num_ctx=16384` |
| KeyError: 'destination' | 会话崩溃 | update_state 和委派工具**同批并行执行**，状态还没写入 | `.get()` + 缺失时返回引导信息 |
| 小模型随机输出坏格式 | 偶发崩溃 | 4B 模型能力边界 | 工具内部包 3 次重试 |

## 4. 动手实验（按难度递增）

1. **改提示词看行为变化**：把协调员 system_prompt 里"流行乐"相关删掉，观察它怎么处理 genre；
   把 travel_agent 的"不能再追问"删掉，看它反问用户（对比 4B 模型听不听话）
2. **加一个状态字段**：给 WeddingState 加 `budget: str`，update_state 加参数，
   提示协调员先问预算——体会状态是"共享记事本"
3. **加第四个专家**：写个 `photographer_agent`（用 Tavily 搜摄影师），
   包成 `search_photographers` 工具，加进协调员工具列表——你就独立复刻了整个模式
4. **换大脑**：`init_chat_model` 改成智谱（model_provider 走 openai 兼容、
   base_url=https://open.bigmodel.cn/api/paas/v4、model="glm-5.3"），
   对比 4B 本地和云端大模型在工具调用稳定性上的差距（把 num_ctx 那些兜底去掉试试）
5. **直接玩 API**：浏览器开 http://127.0.0.1:2024/docs，
   不用前端直接创建 thread / 发 run——理解 marry-ai 只是在替你调这些接口

## 5. 运行速查

```powershell
# 后端（langchain 目录，conda langgraphy 环境，必须 UTF8）
cd "d:\python code test\langchain"
$env:PYTHONUTF8=1; langgraph dev --port 2024

# 前端（另开终端）
cd "d:\python code test\langchain\marry-ai"
npx -y pnpm dev
# 浏览器 http://localhost:3000（.env.local 已配好 wedding_agent）

# 终端版（不走网页，直接 .venv）
& "d:\python code test\langchain\.venv\Scripts\python.exe" "d:\python code test\langchain\Multi Agent.py"
```

坑位速查：langgraph dev 启动失败后进程会残留并锁死 `.langgraph_api/core.sqlite`（SQLITE_BUSY），
先清残留进程再重启；前端同理，3000 被占会静默换 3001。
