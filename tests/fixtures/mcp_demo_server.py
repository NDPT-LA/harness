"""A tiny MCP server (stdio) used by the tests."""

from mcp.server.mcpserver import MCPServer

server = MCPServer("demo")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@server.tool()
def customer(customer_id: str) -> str:
    """Look up a customer record."""
    return f"customer {customer_id}: Tran Thi B, Da Nang"


@server.tool()
def fail() -> str:
    """Always fails."""
    raise ValueError("database is down")


if __name__ == "__main__":
    server.run()
