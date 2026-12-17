"""PRISM MCP Server package — modular AI agent interface for MD system building."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from typing import Any

_MODULES = ("environment", "build", "validation", "analysis", "pmf_analysis", "trajectory", "generation", "resources")
__all__ = ["inventory", "mcp"]


def _register(server: Any) -> None:
    for module in _MODULES:
        import_module("." + module, __name__).register(server)


def inventory() -> dict[str, Any]:
    """Collect actual registrations without importing the optional server SDK."""
    tools: dict[str, list[str]] = {}
    resources: list[str] = []
    prompts: list[str] = []
    seen: set[tuple[str, str]] = set()

    class Collector:
        def tool(self, *, name=None, **_kwargs):
            def register(fn):
                group = fn.__module__.rsplit(".", 1)[-1]
                return record("tool", name or fn.__name__, tools.setdefault(group, []), fn)

            return register

        def resource(self, uri, **_kwargs):
            return lambda fn: record("resource", uri, resources, fn)

        def prompt(self, *, name=None, **_kwargs):
            return lambda fn: record("prompt", name or fn.__name__, prompts, fn)

    def record(kind, key, names, fn):
        if (kind, key) in seen:
            raise ValueError(f"Duplicate MCP {kind} {key}")
        seen.add((kind, key))
        names.append(key)
        return fn

    _register(Collector())
    return {
        "entry": "prism-mcp",
        "module": "python -m prism.mcp_server",
        "transport": "stdio",
        "requires": "prism-md[mcp]",
        "tools": tools,
        "resources": resources,
        "prompts": prompts,
    }


@lru_cache(maxsize=1)
def _server() -> Any:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise SystemExit("Install prism-md[mcp] to start prism-mcp") from exc
    server = FastMCP("prism")
    _register(server)
    return server


def __getattr__(name: str) -> Any:
    if name == "mcp":
        return _server()
    raise AttributeError(name)
