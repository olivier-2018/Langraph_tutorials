from langchain_openai import ChatOpenAI
from langchain_ollama.llms import OllamaLLM
from langchain_ollama.chat_models import ChatOllama
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

# Tool
def multiply(a: int, b: int) -> int:
    """Multiplies a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

# LLM with bound tool

# llm = ChatOpenAI(model="gpt-4o")
# llm_with_tools = llm.bind_tools([multiply])

# OBS! OllamaLLM does NOT have a.bind_tools method
llama32_llm = ChatOllama(model="llama3.2:3b", temperature=0)
gptoss_llm = ChatOllama(model="gpt-oss:20b", temperature=0)

llama32_llm_with_tools = llama32_llm.bind_tools([multiply])
gptoss_llm_with_tools = gptoss_llm.bind_tools([multiply])

# Node
# def tool_calling_llm(state: MessagesState):
#     return {"messages": [llm_with_tools.invoke(state["messages"])]}

def tool_calling_gptoss_llm(state: MessagesState):
    return {"messages": [gptoss_llm_with_tools.invoke(state["messages"])]}

# Build graph
builder = StateGraph(MessagesState)
# builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tool_calling_llm", tool_calling_gptoss_llm)
builder.add_node("tools", ToolNode([multiply]))
builder.add_edge(START, "tool_calling_llm")
builder.add_conditional_edges(
    "tool_calling_llm",
    # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
    # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
    tools_condition,
)
builder.add_edge("tools", END)

# Compile graph
graph = builder.compile()