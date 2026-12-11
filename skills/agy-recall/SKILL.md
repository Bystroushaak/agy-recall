---
name: agy-recall
description: Three-tier associative memory for Antigravity (L0 NOW.md + TTL pins, L1 topics/, L2 episodes/ dry index) with an async Stop-hook transcript distiller. Load when tuning recall, extraction, episode navigation, pinning, or writing durable memories.
---

# agy-recall — three-tier memory for Antigravity

Local, file-based associative memory for the Antigravity harness. All state, SQLite embeddings, and logs live under `~/.cache/agy-recall/`, and memory markdown files live under `~/.gemini/config/memory/`.

## Design principles (Connectome-inspired)

- **Dry index vs. agent memory:** The async `memory_extractor.py` (an off-policy background distiller) builds a *dry index* — verifiable facts, file paths, verbatim quotes, and pointers back to `transcript.jsonl`. Any first-person or nuanced reflections should be written directly by the main agent into `topics/` or `episodes/`.
- **Lived vs. witnessed:** Clearly separate events that happened directly in a session (*lived*) from imported/external records (*witnessed* — always attribute the source rather than adopting them as direct experience).
- **As-of vantage (no hindsight):** Record state, uncertainties, and open questions as they stood at the time, not as retrospective post-mortems.
- **No telephone game on consolidation:** When rewriting or cleaning up an L1 topic file, re-read the underlying **L2 episodes** (or raw transcripts) instead of summarizing L1 from L1.
- **`read once -> decide -> pin`:** Pulling an old L2 episode via `recall` is a one-shot transient read (it rolls out with the context window). Anything that should stay active across sessions belongs explicitly in `## Pinned` inside `NOW.md` with a TTL.

## Three tiers (progressive disclosure)

- **L0 (`~/.gemini/config/memory/NOW.md`):** Short live state + optional `## Pinned` section (pins with `[ttl: YYYY-MM-DD]` preserved across extractor refreshes) + auto-generated L1 topic map. Injected at `SessionStart`; expired or expiring-soon pins (<= 3 days) are loudly surfaced in `## Pin warnings (TTL)`. Not embedded.
- **L1 (`~/.gemini/config/memory/topics/*.md`):** Distilled topical memory with pointers down to L2 (`episodes/...`). Indexed by `agy-recall` (along with any extra read-only directories configured in `sources.toml`).
- **L2 (`~/.gemini/config/memory/episodes/YYYY-MM-DD-*.md`):** Episodic detail with direct links to `transcript.jsonl` (`conversation://<id>` + step range). Excluded from automatic `PreInvocation` recall — navigated on demand via `timeline`, `search-episodes`, and `recall`.

## Pins in `NOW.md`

```markdown
## Pinned
- [ttl: 2026-12-31] Short reminder, decision, or pointer to an L2 episode.
```

`memory_extractor.py` preserves `## Pinned` whenever it refreshes `## Live state`. Expiry never silently deletes a pin — `SessionStart` flags it loudly so the agent or user can decide whether to extend or remove it.

## Hooks (`~/.gemini/config/hooks.json`)

- `SessionStart` (`agy_recall.py hook-session`): incrementally reindexes sources, prunes stale session state (> 14 days), checks pin TTLs, and injects `NOW.md`.
- `PreInvocation` (`agy_recall.py hook-invocation`): on each new user prompt, retrieves the closest unseen chunks from L1/configured sources (hybrid dense cosine + rare-term lexical boost) and injects them as a `systemMessage`.
- `Stop` (`memory_extractor.py hook-stop`): non-blocking trigger. Once >= 6 new user turns accumulate in the active conversation (or >= 2 in another conversation idle > 15 min), spawns `memory_extractor.py run` detached under `flock` with `AGY_MEMORY_EXTRACTOR=1` (prevents recursion).

## Manual commands

```
~/.cache/agy-recall/venv/bin/python ~/.gemini/config/skills/agy-recall/agy_recall.py query "text"
~/.cache/agy-recall/venv/bin/python ~/.gemini/config/skills/agy-recall/agy_recall.py timeline --limit 20
~/.cache/agy-recall/venv/bin/python ~/.gemini/config/skills/agy-recall/agy_recall.py search-episodes "keyword"
~/.cache/agy-recall/venv/bin/python ~/.gemini/config/skills/agy-recall/agy_recall.py recall <slug-or-filename>
~/.cache/agy-recall/venv/bin/python ~/.gemini/config/skills/agy-recall/memory_extractor.py run --conversation <id> --force
~/.cache/agy-recall/venv/bin/python ~/.gemini/config/skills/agy-recall/memory_extractor.py rebuild-map
```
