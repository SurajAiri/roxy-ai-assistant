#!/usr/bin/env python3
"""
Qwen2.5-1.5B-Instruct with Real MCP Protocol
This creates a proper MCP client that uses actual MCP JSON-RPC messages
"""

import asyncio
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import aiohttp
import requests
import websockets

# Install: pip install fastmcp websockets aiohttp requests


@dataclass
class MCPMessage:
    """MCP Protocol Message Structure"""

    jsonrpc: str = "2.0"
    id: Optional[str] = None
    method: Optional[str] = None
    params: Optional[Dict] = None
    result: Optional[Any] = None
    error: Optional[Dict] = None


class MCPClient:
    """Real MCP Client that speaks proper MCP protocol"""

    def __init__(self, server_url: str = "http://localhost:8000"):
        self.server_url = server_url
        self.session = None
        self.available_tools = []
        self.available_resources = []

    async def connect(self):
        """Connect to FastMCP HTTP server"""
        try:
            self.session = aiohttp.ClientSession()

            # Test connection - try the MCP endpoint directly
            test_message = {
                "jsonrpc": "2.0",
                "id": "test",
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1.0.0"},
                },
            }

            async with self.session.post(
                f"{self.server_url}/mcp",
                json=test_message,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
            ) as response:
                if response.status == 200:
                    print("✅ Connected to FastMCP HTTP server")
                else:
                    print(f"⚠️  Server responded with status {response.status}")
                    print(f"Response: {await response.text()}")

            # Initialize MCP session
            await self.initialize_session()
            await self.list_tools()
            await self.list_resources()

        except Exception as e:
            print(f"❌ Failed to connect to MCP server: {e}")
            print("Make sure your FastMCP server is running on http://localhost:8000")

    async def send_mcp_message(self, method: str, params: Dict = None) -> Dict:
        """Send proper MCP JSON-RPC message to FastMCP HTTP server"""
        if not self.session:
            raise Exception("Not connected to MCP server")

        message = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": method,
            "params": params or {},
        }

        try:
            async with self.session.post(
                f"{self.server_url}/mcp",
                json=message,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
            ) as response:
                if response.status == 200:
                    return await response.json()
                error_text = await response.text()
                return {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "error": {
                        "code": response.status,
                        "message": f"HTTP {response.status}: {error_text}",
                    },
                }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": message["id"],
                "error": {"code": -32603, "message": f"Request failed: {str(e)}"},
            }

    async def initialize_session(self):
        """Initialize MCP session"""
        try:
            response = await self.send_mcp_message(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "Qwen2.5-MCP-Client", "version": "1.0.0"},
                },
            )
            if "result" in response:
                print("🤝 MCP session initialized")
            else:
                print(f"⚠️  Initialize response: {response}")
        except Exception as e:
            print(f"⚠️  Could not initialize session: {e}")

    async def list_tools(self):
        """Get available tools from MCP server"""
        try:
            response = await self.send_mcp_message("tools/list")
            if "result" in response:
                self.available_tools = response["result"].get("tools", [])
                print(
                    f"🛠️  Found {len(self.available_tools)} tools: {[t['name'] for t in self.available_tools]}"
                )
            else:
                print(f"⚠️  Tools list response: {response}")
        except Exception as e:
            print(f"⚠️  Could not list tools: {e}")
            self.available_tools = []

    async def list_resources(self):
        """Get available resources from MCP server"""
        try:
            response = await self.send_mcp_message("resources/list")
            if "result" in response:
                self.available_resources = response["result"].get("resources", [])
                print(f"📚 Found {len(self.available_resources)} resources")
        except Exception as e:
            print(f"⚠️  Could not list resources: {e}")
            self.available_resources = []

    async def call_tool(self, tool_name: str, arguments: Dict) -> str:
        """Call a tool using proper MCP protocol"""
        response = await self.send_mcp_message(
            "tools/call", {"name": tool_name, "arguments": arguments}
        )

        if "result" in response:
            content = response["result"].get("content", [])
            if content and len(content) > 0:
                return content[0].get("text", "No result")

        if "error" in response:
            return f"Error: {response['error'].get('message', 'Unknown error')}"

        return "No response"

    async def close(self):
        """Close the HTTP session"""
        if self.session:
            await self.session.close()


class QwenMCPIntegration:
    """Integration between Qwen2.5 and MCP"""

    def __init__(self, ollama_host: str = "http://localhost:11434"):
        self.ollama_host = ollama_host
        self.mcp_client = MCPClient()
        self.model_name = "hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M"

    async def initialize(self):
        """Initialize MCP connection"""
        await self.mcp_client.connect()

    def create_mcp_system_prompt(self) -> str:
        """Create system prompt that teaches Qwen about MCP protocol"""
        tools_info = []
        for tool in self.mcp_client.available_tools:
            schema = tool.get("inputSchema", {})
            required_params = schema.get("required", [])
            properties = schema.get("properties", {})

            param_desc = []
            for param, info in properties.items():
                param_type = info.get("type", "string")
                param_desc.append(f"{param} ({param_type})")

            tools_info.append(f"- {tool['name']}: {tool['description']}")
            if param_desc:
                tools_info.append(f"  Parameters: {', '.join(param_desc)}")

        prompt = f"""You are an AI assistant with access to tools via MCP (Model Context Protocol).

Available tools:
{chr(10).join(tools_info)}

When you need to use a tool, respond with this EXACT JSON format:
{{
  "mcp_call": {{
    "tool": "tool_name",
    "arguments": {{"param1": "value1", "param2": "value2"}}
  }}
}}

Examples:
- For math: {{"mcp_call": {{"tool": "calculator", "arguments": {{"expression": "15*7"}}}}}}
- For files: {{"mcp_call": {{"tool": "list_files", "arguments": {{"directory": ".", "pattern": "*.py"}}}}}}
- For system: {{"mcp_call": {{"tool": "get_system_info", "arguments": {{}}}}}}

IMPORTANT: 
- ALWAYS use tools when they are available for the task
- Use exactly this JSON format when calling tools
- Do NOT perform calculations yourself - use the calculator tool
- Do NOT list files yourself - use the list_files tool
- Do NOT guess system information - use the get_system_info tool"""

        return prompt

    def create_forced_tool_prompt(self) -> str:
        """Create system prompt that forces tool usage for follow-up responses"""
        tools_info = []
        for tool in self.mcp_client.available_tools:
            tools_info.append(f"- {tool['name']}: {tool['description']}")

        return f"""You are an AI assistant that MUST use the available tools when relevant data is provided.

Available tools:
{chr(10).join(tools_info)}

CRITICAL RULES:
1. You have been given tool results - use them to answer the user
2. Do NOT perform your own calculations if calculator results are provided
3. Do NOT make assumptions - use the actual tool results
4. Provide a complete, helpful response based on the tool output
5. If the tool result contains an error, explain that to the user

Your job is to interpret and present the tool results in a helpful way."""

    async def call_qwen(self, message: str, force_tool_usage: bool = False) -> str:
        """Call Qwen2.5 model"""
        if force_tool_usage:
            system_prompt = self.create_forced_tool_prompt()
        else:
            system_prompt = self.create_mcp_system_prompt()

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message},
            ],
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 300},
        }

        try:
            response = requests.post(
                f"{self.ollama_host}/api/chat", json=payload, timeout=30
            )
            response.raise_for_status()
            return response.json().get("message", {}).get("content", "")
        except Exception as e:
            return f"Error calling Qwen: {str(e)}"

    def parse_mcp_call(self, response: str) -> tuple[Optional[str], Optional[Dict]]:
        """Parse Qwen's response for MCP calls"""
        try:
            # Look for JSON in the response
            start = response.find("{")
            end = response.rfind("}") + 1

            if start == -1 or end == 0:
                return None, None

            json_str = response[start:end]
            parsed = json.loads(json_str)

            if "mcp_call" in parsed:
                mcp_call = parsed["mcp_call"]
                return mcp_call.get("tool"), mcp_call.get("arguments", {})

        except json.JSONDecodeError:
            pass

        return None, None

    def should_use_tool(self, user_message: str) -> bool:
        """Determine if the user message requires tool usage"""
        user_lower = user_message.lower()

        # Math-related keywords
        math_keywords = [
            "calculate",
            "compute",
            "math",
            "*",
            "+",
            "-",
            "/",
            "=",
            "multiply",
            "divide",
            "add",
            "subtract",
            "square root",
            "sqrt",
            "power",
            "^",
            "**",
            "sum",
            "average",
            "mean",
        ]

        # File-related keywords
        file_keywords = [
            "list files",
            "show files",
            "files in",
            "directory",
            "folder",
            ".py",
            ".txt",
            ".json",
            "ls",
            "dir",
        ]

        # System-related keywords
        system_keywords = [
            "system info",
            "operating system",
            "os",
            "platform",
            "system information",
            "what system",
            "running on",
        ]

        # Check if any keywords match
        for keyword in math_keywords + file_keywords + system_keywords:
            if keyword in user_lower:
                return True

        # Check for number patterns that suggest calculation
        import re

        if re.search(r"\d+\s*[\+\-\*\/\^]\s*\d+", user_message):
            return True

        return False

    async def process_message(self, user_message: str) -> str:
        """Process user message with MCP integration"""
        print(f"\n👤 User: {user_message}")

        # Get Qwen's response
        qwen_response = await self.call_qwen(user_message)
        print(f"🤖 Qwen raw response: {qwen_response}")

        # Check if Qwen wants to use a tool
        tool_name, arguments = self.parse_mcp_call(qwen_response)

        if tool_name:
            print(f"🔧 MCP tool call detected: {tool_name}({arguments})")

            # Make real MCP call
            tool_result = await self.mcp_client.call_tool(tool_name, arguments)
            print(f"✅ MCP tool result: {tool_result}")

            # Get final response from Qwen with the tool result - FORCE tool usage
            follow_up_prompt = f"""The user asked: "{user_message}"

Tool '{tool_name}' was called and returned this result:
{tool_result}

Based on this tool result, provide a complete and helpful answer to the user's question. Use the actual tool result, do not calculate or guess on your own."""

            final_response = await self.call_qwen(
                follow_up_prompt, force_tool_usage=True
            )
            return final_response

        if self.should_use_tool(user_message):
            print("🚨 Message requires tool usage but Qwen didn't call a tool!")

            # Try to guide Qwen more forcefully
            guided_prompt = f"""The user asked: "{user_message}"

This question requires using one of your available tools. You MUST respond with a tool call in JSON format.
Do NOT try to answer directly. Use the appropriate tool first.

Respond with the exact JSON format for the tool call."""

            guided_response = await self.call_qwen(guided_prompt)
            print(f"🔄 Guided response: {guided_response}")

            # Try to parse the guided response
            tool_name, arguments = self.parse_mcp_call(guided_response)

            if tool_name:
                print(f"🔧 Guided tool call: {tool_name}({arguments})")
                tool_result = await self.mcp_client.call_tool(tool_name, arguments)
                print(f"✅ Tool result: {tool_result}")

                follow_up_prompt = f"""The user asked: "{user_message}"

Tool '{tool_name}' returned: {tool_result}

Provide a complete answer based on this tool result."""

                final_response = await self.call_qwen(
                    follow_up_prompt, force_tool_usage=True
                )
                return final_response
            return f"I should use a tool to answer your question, but I'm having trouble determining which one. Available tools: {[t['name'] for t in self.mcp_client.available_tools]}"

        print("💬 No tool needed - direct response")
        return qwen_response


async def main():
    """Main interactive function"""
    print("🚀 Qwen2.5 + Real MCP Protocol Integration")
    print("=" * 50)

    # Initialize
    integration = QwenMCPIntegration()
    await integration.initialize()

    # Interactive mode
    print("\n🎮 Interactive Mode - Chat with Qwen + MCP")
    print("Type 'quit' to exit")

    while True:
        try:
            user_input = input("\n👤 You: ")
            if user_input.lower() in ["quit", "exit", "q"]:
                break

            result = await integration.process_message(user_input)
            print(f"🤖 Qwen: {result}")

        except KeyboardInterrupt:
            break

    # Cleanup
    await integration.mcp_client.close()
    print("\n👋 Thanks for testing Qwen + MCP!")


if __name__ == "__main__":
    asyncio.run(main())
