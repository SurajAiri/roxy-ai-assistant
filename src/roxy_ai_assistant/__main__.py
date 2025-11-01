# Entry point
import asyncio

from roxy_ai_assistant.process_manager import ProcessManager

# Example MCP server address configuration
# {
#         "time": {
#             "transport": "stdio",  # Local subprocess communication
#             "command": "python",
#             "args": [
#                 "/Users/suraj/vscode/aiml/study/mcp_langchain_test/mcp/chat_mcp.py"
#             ],
#         },
#         "math": {
#             "transport": "streamable_http",  # HTTP-based remote server
#             "url": "http://localhost:8000/mcp",
#         },
#     }


async def main():
    mcp_address = {
        "general_mcp": {
            "transport": "stdio",
            "command": "python",
            "args": [
                "/Users/suraj/vscode/aiml/genai/projects/roxy-ai-assistant/mcp/general_mcp.py"
            ],
        }
    }
    pm = ProcessManager(mcp_address)
    await pm.init()
    pm.start()
    try:
        while pm.is_running:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        pm.stop()


if __name__ == "__main__":
    asyncio.run(main())
