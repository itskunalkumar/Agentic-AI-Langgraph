from langgraph.graph import StateGraph, START,END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import SystemMessage
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.tools import tool, BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient 
import aiosqlite
import requests
import asyncio
import threading
import os
load_dotenv()

llm = ChatGroq(model = "openai/gpt-oss-120b")

# Dedicated async loop for backend tasks
_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()

def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)

def run_async(coro):
    return _submit_async(coro).result()

def submit_async_tasks(coro):
    "Schedule a coroutine on the backend event loop."
    return _submit_async(coro)


search = GoogleSerperAPIWrapper(gl="us", hl="en")

@tool
def search_tool(query: str) -> str:
    """
    Search the internet for real-time and latest information.
    Use this tool for current stock prices, news, weather,
    recent events, and information requiring updated data.
    """
    return search.run(query)

tools = [search_tool]

client = MultiServerMCPClient(
    {
        "arith": {
            "transport": "stdio",
            "command": "python3",
            "args": ["Users\kunal\Desktop\mcp-math-server\main.py"],
        }   
    }
)

@tool
def get_stock_price(symbol:str) ->dict:
    """Fetch latest stock price for a given symbol (e.g. "APPL", "TSLA")
        Using Alpha Vantage with API key in URL."""
    api_key = os.getenv("ALPHA_API_KEY")
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    r = requests.get(url)
    return r.json()

def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(client.get_tools())
    except Exception:
        return []
    
mcp_tools = load_mcp_tools()

tools = [search_tool, get_stock_price, *mcp_tools]
llm_with_tools = llm.bind_tools(tools) if tools else llm

tool_node = ToolNode(tools)

class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage],add_messages]
    
async def chat_node(state: ChatState):
    system_prompt = SystemMessage(
        content="""
        You are an intelligent AI assistant with access to three tools.

        Tool selection rules:
        - Use search_tool for latest news and current information.
        - Use get_stock_price for stock market prices.
        - Use calculator for mathematical calculations.
        - Use search_tool as a fallback if stock data is unavailable.
        - Never fabricate real-time information.
        - Mention the source and date of retrieved information.
        - Respond directly to general conversational questions.
        """
    )
    messages = [system_prompt] + state['messages']
    response = await llm_with_tools.ainvoke(messages)
    return {'messages':[response]}

tool_node = ToolNode(tools) if tools else None

async def _init_checkpointer():
    conn = await aiosqlite.connect(database="chatbot.db")
    return AsyncSqliteSaver(conn)

checkpointer = run_async(_init_checkpointer())

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, 'chat_node')
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge('tools','chat_node')

chatbot = graph.compile(checkpointer=checkpointer)

async def _alist_threads():
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)

def retrieve_all_threads():       
    return run_async(_alist_threads())
