from langgraph.graph import StateGraph, START
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langgraph.types import interrupt, Command
from dotenv import load_dotenv
import requests
import os
load_dotenv()


llm = ChatGroq(model = "openai/gpt-oss-120b")

@tool
def get_stock_price(symbol:str) ->dict:
    """Fetch latest stock price for a given symbol (e.g. "APPL", "TSLA")
        Using Alpha Vantage with API key in URL."""
    api_key = os.getenv("ALPHA_API_KEY")
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    r = requests.get(url)
    return r.json()



@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate buying or purchasing stock shares.

    Call this tool whenever the user explicitly
    requests to buy or purchase shares.

    Args:
        symbol: Stock ticker symbol, such as TSLA,
                AAPL, MSFT or NVDA.
        quantity: Number of shares to purchase.

    Human approval is required before completing
    the simulated purchase.
    """

    symbol = symbol.strip().upper()

    if quantity <= 0:
        return {
            "status": "error",
            "message": "Quantity must be greater than zero."
        }

    decision = interrupt(
        f"Approve buying {quantity} shares of "
        f"{symbol}? (yes/no)"
    )

    if isinstance(decision, str) and (
        decision.strip().lower() == "yes"
    ):
        return {
            "status": "success",
            "message": (
                f"Simulated purchase completed for "
                f"{quantity} shares of {symbol}."
            ),
            "symbol": symbol,
            "quantity": quantity
        }

    return {
        "status": "cancelled",
        "message": (
            f"Purchase of {quantity} shares "
            f"of {symbol} was declined."
        ),
        "symbol": symbol,
        "quantity": quantity
    }

        
tools = [get_stock_price, purchase_stock]
llm_with_tools = llm.bind_tools(tools)
tool_node = ToolNode(tools)

class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage],add_messages]
    
def chat_node(state: ChatState):
    system_prompt = SystemMessage(
        content="""
        You are an intelligent stock market assistant
        with access to two tools:

        1. get_stock_price
        2. purchase_stock

        STRICT TOOL SELECTION RULES:

        - If the user asks for a stock price,
          call get_stock_price.

        - If the user requests to buy or purchase
          shares, you MUST call purchase_stock.

        - Automatically convert company names
          into their stock ticker symbols.

        Examples:
        Tesla = TSLA
        Apple = AAPL
        Microsoft = MSFT
        Google = GOOGL
        NVIDIA = NVDA
        Amazon = AMZN

        - If the user says "Buy 5 shares of Tesla",
          call purchase_stock with symbol="TSLA"
          and quantity=5.

        - Do not ask for a ticker symbol if the
          company can be identified confidently.

        - Do not ask for purchase confirmation
          yourself. The purchase_stock tool handles
          human approval through interrupt().

        - Never bypass human approval.

        - All purchases are simulations only.

        - Never fabricate stock prices or
          successful purchases.

        - Respond directly to general questions.
        """
    )
    messages = [system_prompt] + state['messages']
    response = llm_with_tools.invoke(messages)
    print("Tool Calls:", response.tool_calls)
    return {'messages':[response]}

memory = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=memory)

# -------------------
# Simple usage example (CLI with HITL)
# -------------------

if __name__ == "__main__":
    
    thread_id = 'demo-thread' 
    
    while True:
        user_input = input("You: ").strip()
        if user_input.lower().strip() in {"exit","quit"}:
            print("Goodbye!")
            break
        if not user_input:
            continue
    
        state = {"messages":[HumanMessage(content = user_input)]}
        
        result = chatbot.invoke(state, config={"configurable": {"thread_id": thread_id}})
        
        interrupts = result.get("__interrupt__",[])
        
        if interrupts:
            prompt_to_human = interrupts[0].value
            print(f"HITL: {prompt_to_human}")
            decision = input("Your Decision: ").strip().lower()
            
            result = chatbot.invoke(Command(resume = decision), config={"configurable": {"thread_id": thread_id}})

        messages = result["messages"]
        last_msg = messages[-1]
        print(f"Bot: {last_msg.content}\n")