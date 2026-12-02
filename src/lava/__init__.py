"""lava — a voice-first document agent with a web console.

Package layout:

* ``lava.tools``  — the agent's toolkit (see ``tools-plan.txt``): file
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

__version__ = "0.2.0"


def __getattr__(name: str):
    """``__author__`` rides the package's own metadata — pyproject.toml
    is the single source of truth (see ``lava/about.py``, which reads
    it out), so nothing about the author is written down twice."""
    if name == "__author__":
        from lava.about import author
        return author()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
