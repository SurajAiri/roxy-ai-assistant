from fastmcp import FastMCP

app = FastMCP(name="MCP Chat Example")


@app.tool
def get_current_time() -> str:
    """Get the current system time."""
    from datetime import datetime

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


if "__main__" == __name__:
    app.run(transport="http", host="0.0.0.0", port=8000)
