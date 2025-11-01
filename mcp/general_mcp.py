from fastmcp import FastMCP

app = FastMCP(name="MCP Chat Example")


@app.tool
def get_current_datetime() -> str:
    """Get the current system date and time."""
    from datetime import datetime

    return datetime.now().strftime("%B %d, %Y %I:%M:%S %p")


if "__main__" == __name__:
    # app.run(transport="http", host="0.0.0.0", port=8000)
    app.run()
