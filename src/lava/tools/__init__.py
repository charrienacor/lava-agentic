"""lava.tools — the agent's toolkit.

Eight groups, twenty-seven tools, one registry:

    file       read_file, write_file, edit_file, grep, search_document,
               send_file, view_image
    shell      bash, serve
    web        search, fetch_content
    documents  local_search, index_documents
    github     github_repo
    sheets     sheet_info, sheet_read, sheet_csv
    office     write_xlsx, write_docx, write_pptx
    memory     context_status, note_write, note_read, result_read,
               result_grep

Plus the open end: MCP (``tools/mcp.py``) — every stdio MCP server
configured in settings.yaml (``mcp.servers``) contributes its tools as
first-class ``mcp_<server>_<tool>`` entries plus the generic
``mcp_list`` / ``mcp_call``, registered at boot when a config with
servers is passed in.

``build_registry()`` wires the kit; every handler is a plain function
of (args, ctx) registered through its module's ``register()``.
"""

from __future__ import annotations

from lava.tools.registry import (Param, ResultStore, Tool,
                                 ToolContext, ToolRegistry, ToolResult)
from lava.tools import files, github, indexer, memory, office, sheets, shell, web


def build_registry(config=None) -> ToolRegistry:
    """The full toolkit, registered and ready to run.

    ``config`` (optional) is what wires the open end of the toolkit:
    its ``mcp_servers`` spawn stdio MCP servers whose tools join this
    registry at boot (see lava.tools.mcp.attach)."""
    registry = ToolRegistry()
    for module in (files, shell, web, indexer, github, sheets, office,
                   memory):
        module.register(registry)
    if config is not None and getattr(config, "mcp_servers", None):
        from lava.tools import mcp
        mcp.attach(registry, config)
    return registry


__all__ = ["build_registry", "files", "shell", "web", "indexer", "github",
           "sheets", "office", "memory", "mcp", "Tool", "ToolResult",
           "ToolContext", "ToolRegistry", "ResultStore", "Param"]
