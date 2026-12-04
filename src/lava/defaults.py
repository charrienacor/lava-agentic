"""Defaults shared across the package (budgets, paths, the image
vocabulary).

The split this module keeps: MECHANISM defaults — budgets, caps,
vocabularies, paths — live here as code constants (each a named,
commented, tested value); WORDS live in config/prompts.yaml (the
greeting included — the one user-facing sentence this module once
carried moved there, where every other sentence the user or the model
reads already lives, validated non-empty at boot).
"""

from __future__ import annotations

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
# server down): bigger files index their first slice only.
MAX_FILE_CHARS = 1_500_000

# The image-file vocabulary — ONE list for every consumer: the file
# tools' zip-extractor (tools/files.py), the agent's image-ask triage
# (agent.py), and the filename regex that triage matches asks by
# (derived from this list, never written beside it). A format added
# here is recognized everywhere at once; written per-consumer, the
# three copies this replaces could drift — an image an extractor pulls
# but the agent's triage never notices is exactly the bug a shared
# vocabulary cannot have.
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp",
              ".tif", ".tiff", ".heic")

# the tool sandbox: bash cwd, write_file/edit_file default root, media
# downloads. Relative paths in file tools resolve here.
WORKSPACE_DIR = "workspace"

# where send_file file offers wait for the browser to pick them up
# (served by GET /files/<token>; see lava.web.server)
FILES_DIR = "files"

# offered files expire: an old offer's token stops resolving
FILE_OFFER_TTL_S = 24 * 3600
