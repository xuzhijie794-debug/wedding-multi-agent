"""婚礼协调员 multi-agent。

由根目录 Multi Agent.py 改造而来，供 langgraph dev 暴露为 API：
- 去掉终端 chat 循环，图入口导出为 `agent`
- MCP 工具拉取改为线程安全方式（langgraph 服务器进程内导入时也能跑）
- Chinook.db 用脚本相对路径定位
"""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_community.utilities import SQLDatabase
from langchain_tavily import TavilySearch
from langgraph.types import Command
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()


def _run_async(coro):
    """模块导入期安全跑协程：无事件循环直接 run，有则借独立线程。"""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()


# 1. MCP客户端，包含 Kiwi(航班)、Time 两个 MCP
client = MultiServerMCPClient(
    {
        "travel_server": {
            "transport": "http",
            "url": "https://mcp.kiwi.com"
        },
        "time": {
            "transport": "stdio",
            "command": "uvx",
            "args": [
                "mcp-server-time",
                "--local-timezone=Asia/Shanghai"
            ]
        }
    }
)
# 该版本 MCP 适配器每次工具调用都新建会话，导入期拉一次工具列表即可
tools = _run_async(client.get_tools())

# 2. 模型（kiwi search-flight schema 约 10KB，num_ctx 不够会截断工具调用）
model = init_chat_model(
    model="qwen3.5:4b",
    model_provider="ollama",
    api_key=os.getenv("OLLAMA_API_KEY"),
    base_url=os.getenv("OLLAMA_BASE_URL"),
    num_ctx=16384,
)

# 3. Travel agent
travel_agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="""
    你是一个旅行助手Agent。你为用户搜索到达婚礼地点的理想航班，您不能再追问任何后续问题。
    您必须根据以下标准找到最佳航班选择：
    - 价格（最低，经济舱）
    - 持续时间（最短）
    - 日期（您认为在该地点举行婚礼的最佳时间）
    为了使事情变得简单，只寻找一张票，单程。
    你不会得到额外的信息，只有出发地和目的地。你的工作是批判性地思考最佳选择。
    一旦你找到了最好的选项，让用户知道你的候选列表。
    调用搜索航班工具时，如果是地点在中国，需要使用zh-cn作为Locale参数。
    """
)

# 4. 定义Tavily web_search工具 + Venue agent
web_search = TavilySearch(
    max_results=5,
    topic="general",
)
venue_agent = create_agent(
    model=model,
    tools=[web_search],
    system_prompt="""
    你是场地专家，你在指定的位置搜索满足要求的场地。
    你不能再追问任何后续问题，你必须根据以下标准找到最佳的场地选择：
    - 价格（最低）
    - 容量（完全匹配）
    - 评价（最高）
    您可能需要进行多次搜索以迭代地找到最佳选项。
    """
)

# 5. Chinook 数据库 + Playlist agent
db = SQLDatabase.from_uri(
    f"sqlite:///{Path(__file__).resolve().parents[2] / 'resources' / 'Chinook.db'}"
)


@tool
def query_playlist_db(query: str) -> str:
    """Query the database for playlist information"""

    try:
        return db.run(query)
    except Exception as e:
        return f"Error querying database: {e}"


playlist_agent = create_agent(
    model=model,
    tools=[query_playlist_db],
    system_prompt="""
    你是播放列表专家。查询sql数据库并为给定类型的婚礼策划完美的播放列表。
    一旦你有了你的播放列表，计算播放列表的总时长和成本，每首歌都有一个相关的价格。
    如果在查询数据库时遇到错误，请尝试通过更改查询来修复它们。
    不要空手而归，继续尝试查询数据库，直到你找到一个歌曲列表。
    您可能需要进行多个查询以迭代地找到最佳选项。
    """
)


# 6. 状态与工具
class WeddingState(AgentState):
    origin: str         # 起点
    destination: str    # 目的地
    guest_count: str    # 宾客数量
    genre: str          # 婚礼风格


@tool
def update_state(origin: str, destination: str, guest_count: str, genre: str, runtime: ToolRuntime) -> str:
    """当你询问用户，知道下列所有值时更新State：origin、destination、guest_count、genre"""
    return Command(update={
        "origin": origin,
        "destination": destination,
        "guest_count": guest_count,
        "genre": genre,
        "messages": [ToolMessage("Successfully updated state", tool_call_id=runtime.tool_call_id)]}
        )


@tool
async def search_flights(runtime: ToolRuntime) -> str:
    """旅行Agent搜索飞往理想婚礼地点的航班."""
    origin = runtime.state.get("origin")
    destination = runtime.state.get("destination")
    if not origin or not destination:
        return "错误：state 中缺少 origin 或 destination。请先调用 update_state 更新完整状态后，再重新委派本任务。"

    content = f"查询从{origin}到{destination}的航班"
    for attempt in range(3):  # 小模型偶发输出坏的工具调用 XML，自动重试
        try:
            response = await travel_agent.ainvoke({"messages": [HumanMessage(content)]})
            return response['messages'][-1].content
        except Exception as e:
            if attempt == 2:
                return f"航班查询子Agent连续失败：{e}"
            print(f"（search_flights 第{attempt + 1}次失败，重试…）")


@tool
def search_venues(runtime: ToolRuntime) -> str:
    """场地Agent根据给定的地点和宾客数量寻找最佳的婚礼场地."""
    destination = runtime.state.get("destination")
    capacity = runtime.state.get("guest_count")
    if not destination or not capacity:
        return "错误：state 中缺少 destination 或 guest_count。请先调用 update_state 更新完整状态后，再重新委派本任务。"

    content = f"在{destination}寻找适合{capacity}宾客的婚礼场地"
    for attempt in range(3):  # 小模型偶发输出坏的工具调用 XML，自动重试
        try:
            response = venue_agent.invoke({"messages": [HumanMessage(content)]})
            return response['messages'][-1].content
        except Exception as e:
            if attempt == 2:
                return f"场地搜索子Agent连续失败：{e}"
            print(f"（search_venues 第{attempt + 1}次失败，重试…）")


@tool
def suggest_playlist(runtime: ToolRuntime) -> str:
    """播放列表Agent根据类型风格策划完美的播放列表."""
    genre = runtime.state.get("genre")
    if not genre:
        return "错误：state 中缺少 genre。请先调用 update_state 更新完整状态后，再重新委派本任务。"

    content = f"策划符合{genre}风格的婚礼播放列表的曲目"
    for attempt in range(3):  # 小模型偶发输出坏的工具调用 XML，自动重试
        try:
            response = playlist_agent.invoke({"messages": [HumanMessage(content)]})
            return response['messages'][-1].content
        except Exception as e:
            if attempt == 2:
                return f"播放列表子Agent连续失败：{e}"
            print(f"（suggest_playlist 第{attempt + 1}次失败，重试…）")


# 7. 协调员（图入口）
agent = create_agent(
    model=model,
    tools=[search_flights, search_venues, suggest_playlist, update_state],
    state_schema=WeddingState,
    system_prompt="""
    你是婚礼协调员。你负责与用户沟通，找到更新状态所需的所有信息，并更新到state。
    重要：必须先单独调用 update_state 工具并等它完成，之后才能委派任务；严禁把 update_state 和其他任务放在同一批工具调用里并行执行。
    一旦完成，你就可以委派任务了。将查找航班、搜索场地和策划播放列表的任务委派给您的专家Agent。
    当你收到他们的答案，为我设计一场完美的婚礼方案。
    """
)
