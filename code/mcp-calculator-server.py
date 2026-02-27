import asyncio
import logging
import logging
from mcp.server.fastmcp import FastMCP

# Configure logging for better visibility
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# 1. Create an instance of FastMCP to define and run the server
mcp_app = FastMCP("CalculatorService")

# 2. Define the Calculator Tools
# Use the @mcp_app.tool() decorator to register a function as an MCP tool.
# Type hints are used to define the input and output schemas for the tool.

@mcp_app.tool()
def add(a: int, b: int) -> int:
    """Adds two integers and returns their sum."""
    logging.info(f"Calculator tool 'add' called with a={a}, b={b}")
    return a + b

@mcp_app.tool()
def subtract(a: int, b: int) -> int:
    """Subtracts the second integer from the first and returns the result."""
    logging.info(f"Calculator tool 'subtract' called with a={a}, b={b}")
    return a - b

@mcp_app.tool()
def multiply(a: int, b: int) -> int:
    """Multiplies two integers and returns their product."""
    logging.info(f"Calculator tool 'multiply' called with a={a}, b={b}")
    return a * b

@mcp_app.tool()
def divide(a: int, b: int) -> float:
    """Divides the first integer by the second and returns the result. Handles division by zero."""
    logging.info(f"Calculator tool 'divide' called with a={a}, b={b}")
    if b == 0:
        raise ValueError("Cannot divide by zero.")
    return a / b

if __name__ == "__main__":
    logging.info("Starting MCP Calculator Server with 'streamable-http' transport...")
    mcp_app.run(transport="streamable-http")

