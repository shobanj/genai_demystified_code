# First, ensure you have the mcp package installed:
# pip install model-context-protocol

import asyncio
from mcp import ClientSession, error
from mcp.client.streamable_http import streamable_http_client

async def main():
    """
    Connects to an MCP service, lists resources, and invokes them.
    """
    # In a real scenario, the service_url would be provided or discovered.
    # The mcp library uses streamable-http for this transport.
    service_url = "http://localhost:8000/mcp"

    try:
        # 1. Discover and connect to an MCP service using a streamable-http client.
        # The 'async with' block ensures the connection is properly closed.
        async with streamable_http_client(service_url) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                # Initialize the session with the server
                await session.initialize()
                print(f"Successfully connected to MCP service at {service_url}")

                # 2. List available tools/resources
                # The list_tools() method returns all available tool definitions.
                tools_response = await session.list_tools()
                # The response contains a list of resource types, we filter for 'tools'.
                available_tools = [tool.name for res_type, tools in tools_response if res_type == 'tools' for tool in tools]
                print(f"Available tools: {available_tools}")

                # 3. Invoke a specific tool
                # The agent decides to use the 'web_search' tool.
                # We use call_tool() to execute it with arguments.
                print("\nInvoking 'web_search' tool...")
                search_result = await session.call_tool(
                    "web_search",
                    {"query": "latest news on AI agents"}
                )
                print(f"Web search result: {search_result}")


                # 4. List and get a prompt template
                # While tools are 'called', prompts are typically 'retrieved'
                # and then used with an LLM.
                print("\nListing available prompts...")
                prompts_response = await session.list_prompts()
                available_prompts = [p.name for res_type, prompts in prompts_response if res_type == 'prompts' for p in prompts]
                print(f"Available prompts: {available_prompts}")

                if "summarize_article" in available_prompts:
                    print("Getting 'summarize_article' prompt content...")
                    # Use get_prompt() to retrieve the template
                    prompt_template = await session.get_prompt("summarize_article")
                    print(f"Prompt template retrieved: {prompt_template}")
                    # In a real agent, you would now format this prompt with the
                    # article content and send it to an LLM.
                    print("--> Next step: Format this prompt and send to an LLM.")
                else:
                    print("Could not find 'summarize_article' prompt.")


    except error.MCPError as e:
        print(f"An MCP-specific error occurred: {e}")
    except ConnectionRefusedError:
        print(f"Error: Connection refused. Is the MCP service running at {service_url}?")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    # Run the asynchronous main function
    asyncio.run(main())