"""lava.web — the web console served by ``lava serve --web``.

Audio (mic + speaker) stays on the host device; the browser is a remote
control + mirror: chat through the validated pipeline, duplex-mode
confirmation, zip upload + ingest triggering, and agent interrupt — all over
one WebSocket plus three small HTTP endpoints. Zero dependencies beyond
the stdlib.
"""

from lava.web.events import EventBus
from lava.web.server import WebServer, lan_ip, ws_accept

__all__ = ["EventBus", "WebServer", "lan_ip", "ws_accept"]
