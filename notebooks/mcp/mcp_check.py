# FastMCP Server Setup with Basic Tools

# Step 1: Installation
# Run these commands in your terminal:
# pip install fastmcp
# Or if you use uv:
# uv add fastmcp

import asyncio
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import requests

# Import FastMCP
from fastmcp import FastMCP

# Create the MCP server instance
mcp = FastMCP("TestToolServer")


# Tool 1: Calculator
@mcp.tool()
def calculator(expression: str) -> str:
    """
    Perform mathematical calculations safely.

    Args:
        expression: Mathematical expression to evaluate (e.g., "2+2", "sqrt(16)")

    Returns:
        str: The calculation result
    """
    try:
        # Safe evaluation - only allow math functions
        allowed_names = {
            k: v for k, v in math.__dict__.items() if not k.startswith("__")
        }
        allowed_names.update({"__builtins__": {}})

        result = eval(expression, allowed_names)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"


# Tool 2: File Operations
@mcp.tool()
def list_files(directory: str = ".", pattern: str = "*") -> str:
    """
    List files in a directory with optional pattern matching.

    Args:
        directory: Directory path to search in (default: current directory)
        pattern: File pattern to match (e.g., "*.py", "*.txt")

    Returns:
        str: List of matching files
    """
    try:
        from glob import glob

        path = Path(directory)

        if not path.exists():
            return f"Error: Directory '{directory}' does not exist"

        if not path.is_dir():
            return f"Error: '{directory}' is not a directory"

        # Use glob for pattern matching
        search_pattern = str(path / pattern)
        files = glob(search_pattern)

        if not files:
            return f"No files found matching pattern '{pattern}' in '{directory}'"

        # Format output
        file_list = []
        for file_path in files:
            file_path = Path(file_path)
            if file_path.is_file():
                size = file_path.stat().st_size
                file_list.append(f"{file_path.name} ({size} bytes)")

        return f"Found {len(file_list)} files:\n" + "\n".join(file_list)

    except Exception as e:
        return f"Error: {str(e)}"


# Tool 3: Text File Reader
@mcp.tool()
def read_file(filename: str, max_lines: int = 50) -> str:
    """
    Read content from a text file.

    Args:
        filename: Path to the file to read
        max_lines: Maximum number of lines to read (default: 50)

    Returns:
        str: File content or error message
    """
    try:
        file_path = Path(filename)

        if not file_path.exists():
            return f"Error: File '{filename}' does not exist"

        if not file_path.is_file():
            return f"Error: '{filename}' is not a file"

        # Read file content
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # Limit lines if needed
        if len(lines) > max_lines:
            content = "".join(lines[:max_lines])
            content += f"\n... (showing first {max_lines} lines of {len(lines)} total)"
        else:
            content = "".join(lines)

        return f"Content of '{filename}':\n{content}"

    except UnicodeDecodeError:
        return f"Error: File '{filename}' is not a text file or has encoding issues"
    except Exception as e:
        return f"Error: {str(e)}"


# Tool 4: System Information
@mcp.tool()
def get_system_info() -> str:
    """
    Get basic system information.

    Returns:
        str: System information including OS, current directory, time
    """
    try:
        import platform

        info = {
            "Operating System": platform.system(),
            "OS Version": platform.version(),
            "Python Version": platform.python_version(),
            "Current Directory": str(Path.cwd()),
            "Current Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "User Home": str(Path.home()),
        }

        result = "System Information:\n"
        for key, value in info.items():
            result += f"  {key}: {value}\n"

        return result

    except Exception as e:
        return f"Error: {str(e)}"


# Tool 5: Simple Web Request (Mock - for testing)
@mcp.tool()
def mock_web_request(url: str) -> str:
    """
    Mock web request tool for testing (doesn't actually make requests).

    Args:
        url: URL to "fetch"

    Returns:
        str: Mock response
    """
    # This is a mock for testing - in real use, you might use requests
    # but for testing small LLMs, we'll return predictable responses

    if "weather" in url.lower():
        return "Mock Weather: Sunny, 22°C in requested location"
    if "news" in url.lower():
        return "Mock News: Latest technology updates and AI developments"
    if "time" in url.lower():
        return f"Mock Time: Current time is {datetime.now().strftime('%H:%M:%S')}"
    return f"Mock Response: Successfully connected to {url}"


# Resource: Available Tools Information
@mcp.resource("tools://available")
def get_available_tools() -> str:
    """
    Returns information about available tools.
    """
    tools_info = {
        "calculator": "Perform mathematical calculations",
        "list_files": "List files in a directory",
        "read_file": "Read content from text files",
        "get_system_info": "Get system information",
        "mock_web_request": "Make mock web requests",
    }

    result = "Available Tools:\n"
    for tool, description in tools_info.items():
        result += f"  • {tool}: {description}\n"

    return result


# Prompt: Tool Usage Guide
@mcp.prompt("tool-usage-guide")
def tool_usage_guide() -> str:
    """
    Provides a guide on how to use the available tools.
    """
    guide = """
# Tool Usage Guide

This MCP server provides several tools for basic operations:

## Calculator
- Use for mathematical expressions
- Example: calculator("2 + 2 * 3")
- Supports: +, -, *, /, sqrt(), sin(), cos(), etc.

## File Operations
- list_files("directory", "pattern") - List files
- read_file("filename") - Read file content
- Examples:
  - list_files(".", "*.py") - List Python files
  - read_file("README.md") - Read README file

## System Info
- get_system_info() - Get current system information

## Mock Web Requests
- mock_web_request("url") - Simulate web requests for testing

Use these tools to help with calculations, file management, and basic system operations.
"""
    return guide


# Server runner function
async def run_server():
    """
    Run the FastMCP server
    """
    print("🚀 Starting FastMCP Test Server...")
    print(
        "Available tools: calculator, list_files, read_file, get_system_info, mock_web_request"
    )
    print("Available resources: tools://available")
    print("Available prompts: tool-usage-guide")
    print("Server is running... (Press Ctrl+C to stop)")

    # In a real setup, this would be called by the MCP client
    # For testing, we can run it directly
    await mcp.run()


# # Test function to verify tools work
# def test_tools():
#     """
#     Test all tools to make sure they work
#     """
#     print("🧪 Testing FastMCP Tools...")
#     print("-" * 40)

#     # Test calculator
#     print("1. Testing Calculator:")
#     result = calculator("2 + 2 * 3")
#     print(f"   calculator('2 + 2 * 3') = {result}")

#     # Test system info
#     print("\n2. Testing System Info:")
#     result = get_system_info()
#     print(f"   get_system_info() = {result[:100]}...")

#     # Test file listing
#     print("\n3. Testing File Listing:")
#     result = list_files(".", "*.py")
#     print(f"   list_files('.', '*.py') = {result[:100]}...")

#     # Test mock web request
#     print("\n4. Testing Mock Web Request:")
#     result = mock_web_request("https://api.weather.com")
#     print(f"   mock_web_request('weather') = {result}")

#     # Test resource
#     print("\n5. Testing Resource:")
#     result = get_available_tools()
#     print(f"   get_available_tools() = {result[:100]}...")

#     print("\n✅ All tools tested successfully!")


if __name__ == "__main__":
    print("FastMCP Server Setup")
    print("=" * 50)

    # Test tools first
    # test_tools()

    print("\nTo run the server:")
    print("1. Save this as 'mcp_server.py'")
    print("2. Run: python mcp_server.py")
    print("3. Or use: uvicorn mcp_server:mcp --host 0.0.0.0 --port 8000")

    # You can uncomment this to run the server directly
    # asyncio.run(run_server())
    # asyncio.run(run_server())
    mcp.run(transport="http", host="0.0.0.0", port=8000)
