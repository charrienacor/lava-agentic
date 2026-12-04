"""lava — a tool-using document agent with a web console.

Package layout:

* ``lava.tools``  — the agent's toolkit: file
  operations, shell & processes, web, internal document retrieval, GitHub
  and the memory/context tools. One registry, one result envelope.
* ``lava.agent``  — the tool-using turn loop: plans tool calls, publishes
  a live ``tool`` trace on the bus, composes cited answers.
* ``lava.corpus`` — chat-scoped corpora: ingest / delete / flush /
  sources, on top of ``lava.tools.indexer``.
* ``lava.web``    — the web console (static UI + one WebSocket).
* ``lava.cli``    — ``python -m lava serve --web``: wires it all up.

Everything runs on the standard library alone — the $0/offline story the
web server set (see lava/web/server.py) holds for the whole agent.
"""

def __getattr__(name: str):
    """``__author__`` and ``__version__`` ride the package's own
    metadata — pyproject.toml is the single source of truth for BOTH
    (see ``lava.about``, which reads them out), so nothing about the
    project's identity or its version is written down twice: the
    version once pinned here as a literal is now read from the same
    packaging line ``pip`` reads it from."""
    if name == "__author__":
        from lava.about import author
        return author()
    if name == "__version__":
        from lava.about import version
        return version()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
