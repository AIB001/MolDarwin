"""MolCat's MCP server — the package's interface for an agent.

MolCat is an auditable, modular, hierarchical molecular screening tool.  A
configuration describes a funnel; running it narrows a library from millions of
molecules to a shortlist, and records why every molecule that left did so.  This
package exposes that as MCP tools, two resources and one prompt.

The tools are grouped by the question they answer rather than by the module they
call, because that is the division an agent reasons in:

``environment`` -- can this machine do it?  Probe the 48 declared backends
without installing anything, measure the CPU, memory, disk and accelerators,
list the stage plugins with their contract signatures and determinism, report
which vendored weights are present, and print the citations a result would owe.

``configuration`` -- is this configuration valid, and what would it do?  Parse
and compile strictly, report the funnel that would actually be built, inspect a
model bundle for the digest that pins it, and emit the offline HTML builder.

``screening`` -- run it, and how did it go?  Plan a screen without executing it,
execute one, and read the durable state and audit log of any run.

``results`` -- give me the product.  The verified shortlist, one CSV per stage
with the evidence columns, and a self-contained report carrying no molecule rows.

``audit`` -- why did it decide that?  The reason codes in aggregate, one
molecule's path through the run, the stereocentres 3D embedding chose, and the
recall of a known panel through the whole funnel.

Two properties of this surface are worth stating because they are not the
defaults for a server of this kind.

**The two expensive tools are asynchronous.**  ``screen`` does its work in a
worker thread, so a run that takes an hour does not take the session with it: the
event loop stays free, the client can still be talked to, and a timed-out call
can be recovered.  A synchronous tool function would be invoked inline on the
event loop and would freeze the server for the duration.

**A retry is safe, and that comes from the runner rather than from this
adapter.**  Artifacts are content-addressed and immutable, stage checkpoints are
keyed by cache key rather than by run id, and resuming re-verifies every
committed checkpoint's bytes before re-using it.  So the correct response to a
call that timed out is to call again with the same ``run_id`` and
``resume=True``.  Very little of a scientific pipeline has that property; here it
is load-bearing and can be relied on.

Nothing in this package fetches an asset, installs a package or reaches the
network.  A configuration naming an unprovisioned asset fails on the way in with
the command to run, rather than acquiring a hundred megabytes because an agent
asked a question.

Usage::

    # Browser debug UI
    mcp dev src/molcat/mcp_server.py

    # Claude Code
    claude mcp add --transport stdio molcat -- \\
        python -m molcat.mcp_server
"""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from typing import Any

_MODULES = ("environment", "configuration", "screening", "results", "audit", "resources")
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
        "entry": "molcat-mcp",
        "module": "python -m molcat.mcp_server",
        "transport": "stdio",
        "requires": "molcat[mcp]",
        "tools": tools,
        "resources": resources,
        "prompts": prompts,
    }


@lru_cache(maxsize=1)
def _server() -> Any:
    from ._common import require_mcp

    FastMCP = require_mcp()
    server = FastMCP("molcat")
    _register(server)
    return server


def __getattr__(name: str) -> Any:
    if name == "mcp":
        return _server()
    raise AttributeError(name)
