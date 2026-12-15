from langgraph.graph import StateGraph, START,END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import SystemMessage
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.tools import tool
import sqlite3
import requests
import os
load_dotenv()

llm = ChatGroq(model = "openai/gpt-oss-120b")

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


@tool
def calculator(first_num:float,second_num:float, operation:str) ->dict:
    """Perform a basic arithmetic operation on two numbers.
        Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error":"Division by zero is not allowed"}
            result = first_num / second_num
        return {"first_num":first_num, "second_num":second_num, "operation":operation, "result":result}
    except Exception as e:
        return{"error":str(e)}
    

@tool
def get_stock_price(symbol:str) ->dict:
    """Fetch latest stock price for a given symbol (e.g. "APPL", "TSLA")
        Using Alpha Vantage with API key in URL."""
    api_key = os.getenv("ALPHA_API_KEY")
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    r = requests.get(url)
    return r.json()

tools = [search_tool, get_stock_price, calculator]
llm_with_tools = llm.bind_tools(tools)

tool_node = ToolNode(tools)

class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage],add_messages]
    
def chat_node(state: ChatState):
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
    response = llm_with_tools.invoke(messages)
    return {'messages':[response]}

conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)

checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, 'chat_node')
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge('tools','chat_node')

chatbot = graph.compile(checkpointer=checkpointer)

def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])
        
    return list(all_threads)
