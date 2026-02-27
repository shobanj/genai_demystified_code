# To run this script, you'll need to install the following libraries:
# pip install langchain langchain-openai

import os
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain.messages import SystemMessage, HumanMessage

from dotenv import load_dotenv

load_dotenv()

# 1. Define a simple tool: a multiplication function
@tool
def multiply(a: float, b: float) -> float:
    """Multiplies two numbers and returns the result."""
    return a * b

# 2. Define another simple tool: an addition function
@tool
def add(a: float, b: float) -> float:
    """Adds two numbers and returns the result."""
    return a + b

# List of tools the agent can use
tools = [multiply, add]

# 3. Instantiate the LLM (the agent's "brain")
# Ensure GROQ_API_KEY is set in your environment variables
llm = ChatOpenAI(
    model=os.environ.get("MODEL"), # e.g., qwen/qwen3-32b
    openai_api_base=os.environ.get("GROQ_API_BASE"), # the base URL to access the model
    openai_api_key=os.environ.get("GROQ_API_KEY"),   # Your secret key
    temperature=0
)

# 4. Create the agent
# This combines the LLM, tools into an executable agent.

agent = create_agent(llm, tools)

# 5. Invoke the agent with a query that requires using the tool
print("--- Invoking Agent with a multi-step calculation ---")
response1 = agent.invoke({"messages" : [HumanMessage("What is 12.5 multiplied by 4 and then added to 10?")]})

print("\n--- Agent Response 1 ---")
for m in response1["messages"]:
    if type(m).__name__ == "ToolMessage": print(f"Tool name: {m.name}")
    print(f"{type(m).__name__}: {m.content}\n----")

print("\n" + "="*50 + "\n")

print("--- Invoking Agent with a simple addition ---")
response2 = agent.invoke({"messages" : [HumanMessage("What is 5.0 plus 3.3?")]})

print("\n--- Agent Response 2 ---")
for m in response2["messages"]:
    if type(m).__name__ == "ToolMessage": print(f"Tool name: {m.name}")
    print(f"{type(m).__name__}: {m.content}\n----")
