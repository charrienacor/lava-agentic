"""Defaults shared across the package (greeting text, budgets, paths)."""

from __future__ import annotations

# the first thing every fresh chat hears. One line: what lava is, not a
# marketing pitch — the empty-state hero already says "How can I help".
GREETING = "Hi, I'm Lava. Add sources and ask; I answer from them, with citations."

# the agent's context budget: how many characters of working transcript
# (recent turns, tool digests, notes) the turn loop may carry. Generous
# enough for a multi-tool corpus turn, small enough that a Raspberry Pi
# stays comfortable. context_status reports fill against this.
CONTEXT_BUDGET_CHARS = 24_000

# every tool result that exceeds this is stored whole in the ResultStore
# and the transcript only keeps the digest: oversized results are paged
# back in with result_read / result_grep, never dumped into context.
RESULT_INLINE_CHARS = 1_800

# per-file text cap the indexer reads (a 300 MB log must not take the
# appliance down): bigger files index their first slice only.
MAX_FILE_CHARS = 1_500_000

# the tool sandbox: bash cwd, write_file/edit_file default root, media
# downloads. Relative paths in file tools resolve here.
WORKSPACE_DIR = "workspace"

# where send_file file offers wait for the browser to pick them up
# (served by GET /files/<token>; see lava.web.server)
FILES_DIR = "files"

# offered files expire: an old offer's token stops resolving
FILE_OFFER_TTL_S = 24 * 3600
