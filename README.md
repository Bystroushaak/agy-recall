# agy-recall

Three-tier local associative memory and async background transcript distiller for [Antigravity](https://antigravity.google/) (`agy`).

Plain markdown files on disk, a local ONNX embedding index in SQLite, and three Antigravity hooks (`SessionStart`, `PreInvocation`, `Stop`) — no external vector DB, no cloud memory service.

## Architecture

Memory is split into three progressive-disclosure tiers under `~/.gemini/config/memory/`:

- **L0 — `NOW.md` (session orientation, injected at `SessionStart`):**
  Short `## Live state` bullets, an optional `## Pinned` section with `[ttl: YYYY-MM-DD]` reminders, and an auto-generated `## Topic map (L1)`. Not embedded. Expired or expiring-soon pins (<= 3 days) are loudly surfaced at session start — never silently deleted.
- **L1 — `topics/*.md` (distilled topical memory, recalled at `PreInvocation`):**
  Chunked by markdown headings and paragraphs, embedded locally with `paraphrase-multilingual-MiniLM-L12-v2` (ONNX via `fastembed`), and stored in `~/.cache/agy-recall/index.sqlite`. On each new user prompt, unseen chunks above threshold are injected as a `systemMessage`. Retrieval combines dense cosine similarity with an accent-insensitive rare-term IDF lexical boost so proper nouns and jargon surface even when dense similarity is low.
- **L2 — `episodes/YYYY-MM-DD-*.md` (chronological dry index, on-demand navigation):**
  Detailed episodic slices with provenance links back to `transcript.jsonl` (`conversation://<id>` + step range). Excluded from automatic `PreInvocation` recall to keep context clean; navigated explicitly via `timeline`, `search-episodes`, and `recall`.

## Design principles (Connectome-inspired)

- **Dry index vs. first-person memory:** The async background extractor (`memory_extractor.py`) runs an off-policy model via `agy --print --json-schema` to maintain a *dry index* (verifiable facts, exact paths, verbatim quotes, decisions). Any nuanced or first-person reflections are written directly by the main agent.
- **Lived vs. witnessed:** Direct session events are kept distinct from imported/external notes, which are attributed to their source.
- **As-of vantage:** Entries capture what was known, decided, or open at that moment without retrospective hindsight.
- **Slice-only extraction:** Each run processes only newly accumulated transcript steps (tracked by `last_step_index`), avoiding re-narration of already-known state.
- **L1 corrections.** The extractor compares the transcript with up to six relevant excerpts (16,000 bytes total). If the index is stale, it searches the current topic files lexically. New facts carry a date, an `<!-- agy:auto -->` marker and a link to their L2 episode when available. A `supersedes` correction replaces one uniquely matching marked line and updates its source. Old episodes remain searchable. Remove the marker when taking over a line manually. Unmarked legacy notes are preserved. Missing or ambiguous matches log a warning and append the correction unless the fact is already present.
- **No telephone game on consolidation:** Rewriting an L1 topic should re-read underlying L2 episodes or transcripts, not summarize L1 from L1.
- **`read once -> decide -> pin`:** Reading an old L2 episode via `recall` is explicitly transient (rolls out with the context window). Anything that should stay active goes into `NOW.md` under `## Pinned` with a TTL.

## Install

Requires Python >= 3.11, [`uv`](https://docs.astral.sh/uv/), and `agy` on `PATH`.

1. **Create the isolated venv** (keeps dependencies separate from system Python):
   ```bash
   mkdir -p ~/.cache/agy-recall
   uv venv ~/.cache/agy-recall/venv
   uv pip install --python ~/.cache/agy-recall/venv/bin/python fastembed numpy
   ```
2. **Copy the skill:**
   ```bash
   mkdir -p ~/.gemini/config/skills
   cp -r skills/agy-recall ~/.gemini/config/skills/
   ```
3. **Initialize the memory directory:**
   ```bash
   mkdir -p ~/.gemini/config/memory/topics ~/.gemini/config/memory/episodes
   cp templates/NOW.md ~/.gemini/config/memory/NOW.md
   ```
4. **Build the initial index** (downloads the multilingual ONNX model into `~/.cache/agy-recall/models/` on first run):
   ```bash
   ~/.cache/agy-recall/venv/bin/python ~/.gemini/config/skills/agy-recall/agy_recall.py index
   ```
5. **Wire the hooks** in `~/.gemini/config/hooks.json` using `templates/hooks.json` as a template (replace `/home/USER` with your actual absolute home path).

## Configuration

- **Memory sources & thresholds:** edit `~/.gemini/config/skills/agy-recall/sources.toml` (`threshold`, `top_k`, `min_prompt_chars`, and `[[source]]` directories).
- **Extractor model:** by default `memory_extractor.py` uses `agy`'s default model. Set `AGY_EXTRACTOR_MODEL` in the environment (or pass `--model` on manual runs) to pin a fast/cheap model for background distillation.
- **Trigger thresholds:** in `memory_extractor.py`, the `Stop` hook spawns a detached `flock`-guarded worker once >= 6 new user turns accumulate in the active conversation, or >= 2 turns in another conversation idle for > 15 minutes. Recursion is prevented via `AGY_MEMORY_EXTRACTOR=1`.

## CLI reference

```bash
PY=~/.cache/agy-recall/venv/bin/python
SKILL=~/.gemini/config/skills/agy-recall

# Reindex L1 sources
$PY $SKILL/agy_recall.py index

# Test associative recall from the terminal
$PY $SKILL/agy_recall.py query "your query text"

# Navigate L2 episodes dry index
$PY $SKILL/agy_recall.py timeline --limit 20
$PY $SKILL/agy_recall.py timeline --from 2026-01-01 --to 2026-01-31
$PY $SKILL/agy_recall.py search-episodes "keyword"
$PY $SKILL/agy_recall.py recall <slug-or-filename>

# Manually run the extractor or rebuild the L0 topic map
$PY $SKILL/memory_extractor.py run --conversation <conversation-id> --force
$PY $SKILL/memory_extractor.py rebuild-map
```

## Development & tests

```bash
uv run --group dev pytest
```

## Privacy

Everything runs locally: embeddings are computed on CPU via ONNX, the SQLite index and extractor state live in `~/.cache/agy-recall/`, and memory files stay in `~/.gemini/config/memory/`. The only model call is `agy --print` during background extraction, using your existing Antigravity CLI configuration.
