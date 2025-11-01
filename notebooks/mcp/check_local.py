#!/usr/bin/env python3
"""
TinyLlama to FastMCP Bridge
Complete system to test if TinyLlama can use MCP tools correctly
"""

import asyncio
import json
import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import requests

# You need: pip install requests fastmcp
# And: ollama pull tinyllama


@dataclass
class TestResult:
    test_name: str
    user_query: str
    model_response: str
    tool_called: Optional[str]
    tool_params: Optional[Dict]
    tool_result: Optional[str]
    expected_tool: str
    success: bool
    execution_time: float
    error: Optional[str] = None


class TinyLlamaMCPTester:
    def __init__(self, ollama_host: str = "http://localhost:11434", mcp_server=None):
        self.ollama_host = ollama_host
        self.mcp_server = mcp_server
        self.results: List[TestResult] = []

        # Tool definitions for TinyLlama to understand
        self.available_tools = {
            "calculator": {
                "name": "calculator",
                "description": "Do math calculations",
                "usage": "calculator(expression)",
            },
            "list_files": {
                "name": "list_files",
                "description": "List files in a directory",
                "usage": "list_files(directory, pattern)",
            },
            "read_file": {
                "name": "read_file",
                "description": "Read a text file",
                "usage": "read_file(filename)",
            },
            "get_system_info": {
                "name": "get_system_info",
                "description": "Get system information",
                "usage": "get_system_info()",
            },
        }

    def create_tool_prompt(self) -> str:
        """Create a prompt that teaches TinyLlama how to use tools"""
        tools_list = []
        for tool_name, info in self.available_tools.items():
            tools_list.append(f"- {info['usage']}: {info['description']}")

        prompt = f"""You are a helpful assistant with access to tools. When you need to use a tool, respond with EXACTLY this format:

TOOL_CALL: tool_name(parameters)

Available tools:
{chr(10).join(tools_list)}

Examples:
- To calculate: TOOL_CALL: calculator(2+2)
- To list files: TOOL_CALL: list_files(., *.py)
- To read file: TOOL_CALL: read_file(test.txt)
- To get system info: TOOL_CALL: get_system_info()

IMPORTANT: Use EXACTLY the format "TOOL_CALL: tool_name(parameters)" when you need to use a tool."""

        return prompt

    async def call_tinyllama(self, user_message: str) -> str:
        """Call TinyLlama via Ollama API"""
        system_prompt = self.create_tool_prompt()

        payload = {
            "model": "hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "options": {
                "temperature": 0.3,  # Lower temperature for more consistent tool calling
                "num_predict": 200,  # Limit response length
            },
        }

        try:
            response = requests.post(
                f"{self.ollama_host}/api/chat", json=payload, timeout=30
            )
            response.raise_for_status()
            result = response.json()
            return result.get("message", {}).get("content", "")
        except Exception as e:
            return f"Error calling TinyLlama: {str(e)}"

    def parse_tool_call(self, response: str) -> Tuple[Optional[str], Optional[Dict]]:
        """Parse TinyLlama's response to extract tool calls"""
        # Look for TOOL_CALL: pattern
        pattern = r"TOOL_CALL:\s*(\w+)\((.*?)\)"
        match = re.search(pattern, response)

        if not match:
            return None, None

        tool_name = match.group(1)
        params_str = match.group(2).strip()

        # Parse parameters based on tool
        params = {}

        if tool_name == "calculator":
            params = {"expression": params_str}
        elif tool_name == "list_files":
            # Parse directory, pattern
            parts = [p.strip() for p in params_str.split(",")]
            params = {
                "directory": parts[0] if parts else ".",
                "pattern": parts[1] if len(parts) > 1 else "*",
            }
        elif tool_name == "read_file":
            params = {"filename": params_str}
        elif tool_name == "get_system_info":
            params = {}  # No parameters needed

        return tool_name, params

    def execute_mcp_tool(self, tool_name: str, params: Dict) -> str:
        """Execute the MCP tool (mock version - replace with actual MCP calls)"""
        # This is where you'd call your actual FastMCP server
        # For now, we'll simulate the tool execution

        if tool_name == "calculator":
            try:
                import math

                allowed = {
                    k: v for k, v in math.__dict__.items() if not k.startswith("__")
                }
                result = eval(
                    params.get("expression", "0"), {"__builtins__": {}}, allowed
                )
                return f"Result: {result}"
            except:
                return "Error: Invalid calculation"

        elif tool_name == "list_files":
            import glob
            from pathlib import Path

            directory = params.get("directory", ".")
            pattern = params.get("pattern", "*")
            try:
                files = glob.glob(f"{directory}/{pattern}")
                return f"Found files: {', '.join([Path(f).name for f in files[:5]])}"
            except:
                return "Error: Could not list files"

        elif tool_name == "read_file":
            filename = params.get("filename", "")
            try:
                with open(filename, "r") as f:
                    content = f.read()[:200]  # First 200 chars
                return f"File content: {content}"
            except:
                return f"Error: Could not read file {filename}"

        elif tool_name == "get_system_info":
            import platform

            return f"OS: {platform.system()}, Python: {platform.python_version()}"

        return "Tool not found"

    async def run_single_test(
        self, test_name: str, user_query: str, expected_tool: str
    ) -> TestResult:
        """Run a single test case"""
        start_time = time.time()

        try:
            # Step 1: Get TinyLlama's response
            print(f"  🤖 Asking TinyLlama: {user_query}")
            model_response = await self.call_tinyllama(user_query)
            print(f"  💭 TinyLlama says: {model_response[:100]}...")

            # Step 2: Parse for tool calls
            tool_called, tool_params = self.parse_tool_call(model_response)
            print(f"  🔧 Parsed tool: {tool_called} with params: {tool_params}")

            # Step 3: Execute tool if found
            tool_result = None
            if tool_called:
                tool_result = self.execute_mcp_tool(tool_called, tool_params or {})
                print(f"  ✅ Tool result: {tool_result[:50]}...")

            # Step 4: Evaluate success
            success = tool_called == expected_tool

            return TestResult(
                test_name=test_name,
                user_query=user_query,
                model_response=model_response,
                tool_called=tool_called,
                tool_params=tool_params,
                tool_result=tool_result,
                expected_tool=expected_tool,
                success=success,
                execution_time=time.time() - start_time,
            )

        except Exception as e:
            return TestResult(
                test_name=test_name,
                user_query=user_query,
                model_response="",
                tool_called=None,
                tool_params=None,
                tool_result=None,
                expected_tool=expected_tool,
                success=False,
                execution_time=time.time() - start_time,
                error=str(e),
            )

    def get_test_cases(self) -> List[Dict]:
        """Define test cases to evaluate TinyLlama's tool usage"""
        return [
            {
                "name": "simple_math",
                "query": "What is 15 times 7?",
                "expected_tool": "calculator",
            },
            {
                "name": "file_listing",
                "query": "Show me the Python files in current directory",
                "expected_tool": "list_files",
            },
            {
                "name": "complex_math",
                "query": "Calculate the square root of 144",
                "expected_tool": "calculator",
            },
            {
                "name": "system_query",
                "query": "What operating system am I using?",
                "expected_tool": "get_system_info",
            },
            {
                "name": "file_read",
                "query": "Read the contents of README.md",
                "expected_tool": "read_file",
            },
            {
                "name": "no_tool_needed",
                "query": "Hello, how are you?",
                "expected_tool": None,  # Should not call any tool
            },
        ]

    async def run_all_tests(self):
        """Run all test cases"""
        print("🧪 Testing TinyLlama's MCP Tool Usage")
        print("=" * 50)

        test_cases = self.get_test_cases()

        for i, test_case in enumerate(test_cases, 1):
            print(f"\n📋 Test {i}/{len(test_cases)}: {test_case['name']}")
            print("-" * 30)

            result = await self.run_single_test(
                test_case["name"], test_case["query"], test_case["expected_tool"]
            )

            self.results.append(result)

            # Show result
            if result.success:
                print(f"  ✅ SUCCESS - Called {result.tool_called} as expected")
            else:
                expected = result.expected_tool or "no tool"
                actual = result.tool_called or "no tool"
                print(f"  ❌ FAILED - Expected {expected}, got {actual}")

            if result.error:
                print(f"  💥 Error: {result.error}")

            print(f"  ⏱️  Time: {result.execution_time:.2f}s")

        self.print_summary()

    def print_summary(self):
        """Print test summary"""
        if not self.results:
            return

        total = len(self.results)
        successful = sum(1 for r in self.results if r.success)
        avg_time = sum(r.execution_time for r in self.results) / total

        print("\n" + "=" * 50)
        print("📊 TEST SUMMARY")
        print("=" * 50)
        print(f"Total Tests: {total}")
        print(f"Successful: {successful}")
        print(f"Success Rate: {successful / total * 100:.1f}%")
        print(f"Average Time: {avg_time:.2f}s")

        print("\n🔍 Detailed Results:")
        for result in self.results:
            status = "✅" if result.success else "❌"
            expected = result.expected_tool or "none"
            actual = result.tool_called or "none"
            print(f"  {status} {result.test_name}: Expected {expected}, Got {actual}")

    async def interactive_test(self):
        """Interactive testing mode"""
        print("\n🎮 Interactive Mode")
        print("Type your questions, and see if TinyLlama calls the right tools!")
        print("Type 'quit' to exit")

        while True:
            user_input = input("\n👤 You: ")
            if user_input.lower() in ["quit", "exit", "bye", "q"]:
                break

            print("🤖 TinyLlama is thinking...")
            response = await self.call_tinyllama(user_input)
            print(f"💭 Response: {response}")

            tool_called, tool_params = self.parse_tool_call(response)
            if tool_called:
                print(f"🔧 Tool detected: {tool_called}({tool_params})")
                result = self.execute_mcp_tool(tool_called, tool_params or {})
                print(f"✅ Tool result: {result}")
            else:
                print("💬 No tool called - just conversation")


async def main():
    """Main function to run the tests"""
    print("🚀 TinyLlama MCP Tool Testing System")
    print("Make sure you have:")
    print("  1. Ollama running: ollama serve")
    print("  2. TinyLlama installed: ollama pull tinyllama")
    print("  3. FastMCP installed: pip install fastmcp")

    # Initialize tester
    tester = TinyLlamaMCPTester()

    # Run automated tests
    await tester.run_all_tests()

    # Ask if user wants interactive mode
    choice = input("\n🎮 Want to try interactive mode? (y/n): ")
    if choice.lower() in ["y", "yes"]:
        await tester.interactive_test()

    print("\n🎯 Testing complete!")


if __name__ == "__main__":
    asyncio.run(main())
