"""
Automatic hierarchical memory extractor for Antigravity (L0/L1/L2).

Triggered asynchronously from the Stop hook. Reads unprocessed turns from
conversation transcripts, calls `agy --print` with a JSON schema to distill
durable memories, writes L2 episodes + L1 topic updates + L0 NOW.md, and
refreshes the agy-recall SQLite index.
"""

from __future__ import annotations

import os
import re
import sys
import json
import time
import fcntl
import logging
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass

SKILL_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = SKILL_DIR / "extract_schema.json"
RECALL_SCRIPT = SKILL_DIR / "agy_recall.py"

MEMORY_ROOT = Path.home() / ".gemini" / "config" / "memory"
TOPICS_DIR = MEMORY_ROOT / "topics"
EPISODES_DIR = MEMORY_ROOT / "episodes"
NOW_PATH = MEMORY_ROOT / "NOW.md"

CACHE_DIR = Path.home() / ".cache" / "agy-recall"
STATE_PATH = CACHE_DIR / "extractor_state.json"
LOCK_PATH = CACHE_DIR / "extractor.lock"
LOG_PATH = CACHE_DIR / "extractor.log"
BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"

EXTRACTOR_ENV_VAR = "AGY_MEMORY_EXTRACTOR"
DEFAULT_MODEL = os.environ.get("AGY_EXTRACTOR_MODEL", "")
MIN_USER_TURNS_ACTIVE = 6
MIN_USER_TURNS_IDLE = 2
IDLE_SECONDS = 15 * 60
MAX_TURN_CHARS = 1200
AGY_TIMEOUT_SECONDS = 180
# Linux caps a single argv string at 128 KiB (MAX_ARG_STRLEN); leave some headroom.
MAX_PROMPT_BYTES = 120_000
MAX_RELEVANT_EXCERPTS_BYTES = 16_000
RELEVANT_TOPICS_TOP_K = 6
RELEVANT_TOPICS_THRESHOLD = 0.35
TURN_SEPARATOR = "\n\n"

MAP_START_MARKER = "<!-- AUTO-GENERATED-MAP-START -->"
MAP_END_MARKER = "<!-- AUTO-GENERATED-MAP-END -->"
PIN_HEADING_PREFIXES = ("## pinned", "## připnuté", "## pripnute")

USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
SAFE_SLUG_RE = re.compile(r"[^a-z0-9-]+")
BULLET_DATE_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2})\]\s*")
AUTO_MARKER = "<!-- agy:auto -->"
AUTO_SUFFIX_RE = re.compile(
    rf" {re.escape(AUTO_MARKER)}(?: \*\*Detail \(L2\):\*\* `episodes/[^`]+`)?$"
)

log = logging.getLogger("memory_extractor")


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hook-stop", help="Stop hook: enqueue async extraction when ready.")
    run_cmd = commands.add_parser("run", help="Extract memories from pending transcripts.")
    run_cmd.add_argument("--conversation", help="Process only this conversation ID.")
    run_cmd.add_argument(
        "--force",
        action="store_true",
        help="Ignore turn-count and idle thresholds.",
    )
    run_cmd.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Optional model passed to `agy --model` (defaults to AGY_EXTRACTOR_MODEL or agy default).",
    )
    commands.add_parser("rebuild-map", help="Regenerate the L1 topic map in NOW.md.")
    args = parser.parse_args()

    if args.command == "hook-stop":
        run_stop_hook(json.load(sys.stdin))
    elif args.command == "run":
        run_extraction(
            target_conversation=args.conversation,
            force=args.force,
            model=args.model,
        )
    elif args.command == "rebuild-map":
        rebuild_topic_map()


def setup_logging() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(LOG_PATH),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )


def run_stop_hook(event: dict) -> None:
    """
    Fast non-blocking Stop hook entrypoint.

    Records transcript path for the current conversation and spawns a detached
    background worker when enough unprocessed turns have accumulated.

    Args:
        event: The camelCase JSON payload Antigravity writes to stdin.
    """
    if os.environ.get(EXTRACTOR_ENV_VAR) == "1":
        print("{}")
        return

    conversation_id = event.get("conversationId", "")
    transcript_str = event.get("transcriptPath", "")
    if conversation_id and transcript_str:
        record_seen_transcript(conversation_id, Path(transcript_str))

    if has_extractable_work(active_conversation=conversation_id):
        spawn_background_worker()

    print("{}")


def record_seen_transcript(conversation_id: str, transcript_path: Path) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_PATH.with_suffix(".lock"), "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        state = load_state()
        entry = state.setdefault(conversation_id, {})
        entry["transcript_path"] = str(transcript_path)
        entry.setdefault("last_step_index", -1)
        save_state(state)


def has_extractable_work(active_conversation: str) -> bool:
    state = load_state()
    now = time.time()
    for conv_id, entry in state.items():
        transcript = Path(entry.get("transcript_path", ""))
        if not transcript.exists():
            continue

        last_step = int(entry.get("last_step_index", -1))
        turns = read_new_turns(transcript, last_step)
        user_turns = sum(1 for t in turns if t.role == "user")
        if user_turns >= MIN_USER_TURNS_ACTIVE:
            return True

        age = now - transcript.stat().st_mtime
        if conv_id != active_conversation and user_turns >= MIN_USER_TURNS_IDLE and age >= IDLE_SECONDS:
            return True

    return False


def spawn_background_worker() -> None:
    env = os.environ.copy()
    env[EXTRACTOR_ENV_VAR] = "1"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as log_file:
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "run"],
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=log_file,
            env=env,
            start_new_session=True,
        )


def run_extraction(target_conversation: str | None, force: bool, model: str) -> None:
    """
    Process pending transcript slices under an exclusive lock.

    Args:
        target_conversation: Optional single conversation ID to process.
        force: Process even if turn count is below the automatic threshold.
        model: Optional Antigravity model name for `agy --print`.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.info("another extractor process holds the lock; skipping")
            return

        state = load_state()
        candidates = collect_candidates(state, target_conversation)
        changed = False
        for conv_id, transcript in candidates:
            try:
                if process_conversation(state, conv_id, transcript, force=force, model=model):
                    changed = True
            except Exception:
                if target_conversation:
                    raise
                log.exception("extraction failed for %s; continuing with the rest", conv_id)

        if changed:
            rebuild_topic_map()
            reindex_recall()


def collect_candidates(
    state: dict,
    target_conversation: str | None,
) -> list[tuple[str, Path]]:
    if target_conversation:
        entry = state.get(target_conversation, {})
        known_path = Path(entry["transcript_path"]) if "transcript_path" in entry else None
        if known_path and known_path.exists():
            return [(target_conversation, known_path)]

        fallback = BRAIN_DIR / target_conversation / ".system_generated" / "logs" / "transcript.jsonl"
        if not fallback.exists():
            raise ValueError(f"transcript not found for conversation {target_conversation}")
        return [(target_conversation, fallback)]

    candidates = []
    for conv_id, entry in state.items():
        path = Path(entry.get("transcript_path", ""))
        if path.exists():
            candidates.append((conv_id, path))

    return candidates


def process_conversation(
    state: dict,
    conv_id: str,
    transcript: Path,
    force: bool,
    model: str,
) -> bool:
    entry = state.setdefault(conv_id, {"transcript_path": str(transcript), "last_step_index": -1})
    entry["transcript_path"] = str(transcript)
    last_step = int(entry.get("last_step_index", -1))
    turns = read_new_turns(transcript, last_step)
    if not turns:
        return False

    user_turns = sum(1 for t in turns if t.role == "user")
    age = time.time() - transcript.stat().st_mtime
    if not force:
        enough_active = user_turns >= MIN_USER_TURNS_ACTIVE
        enough_idle = user_turns >= MIN_USER_TURNS_IDLE and age >= IDLE_SECONDS
        if not (enough_active or enough_idle):
            return False

    changed = False
    try:
        while turns:
            relevant_excerpts = retrieve_relevant_topic_excerpts(turns)
            batch = take_batch(conv_id, turns, relevant_excerpts)
            turns = turns[len(batch) :]
            prompt = build_extraction_prompt(conv_id, batch, relevant_excerpts)
            log.info(
                "extracting %s (%d turns, steps %d..%d) with %s",
                conv_id,
                len(batch),
                batch[0].step_index,
                batch[-1].step_index,
                model or "default",
            )
            result = invoke_agy_extractor(prompt, model)
            if result is None:
                break

            if result.get("skip", False):
                log.info("extractor returned skip=true for %s", conv_id)
            else:
                apply_extraction(conv_id, transcript, batch, result)
                changed = True

            entry["last_step_index"] = batch[-1].step_index
            entry["last_extracted_at"] = datetime.now().isoformat(timespec="seconds")
            save_conversation_entry(conv_id, entry)
    except Exception:
        if changed:
            rebuild_topic_map()
            reindex_recall()
        raise

    return changed


def take_batch(
    conv_id: str,
    turns: list[TranscriptTurn],
    relevant_excerpts: str = "",
) -> list[TranscriptTurn]:
    """
    Return the longest leading run of turns whose prompt fits in one argument.

    Always returns at least one turn so that the caller makes progress.
    """
    size = len(build_extraction_prompt(conv_id, [], relevant_excerpts).encode())
    count = 0
    for turn in turns:
        size += len(format_turn(turn).encode()) + len(TURN_SEPARATOR)
        if count and size > MAX_PROMPT_BYTES:
            break
        count += 1

    return turns[:count]


def apply_extraction(
    conv_id: str,
    transcript: Path,
    turns: list[TranscriptTurn],
    result: dict,
) -> None:
    episode_rel = write_episode(conv_id, transcript, turns, result.get("episode"))
    for topic in result.get("topic_updates", []):
        apply_topic_update(topic, episode_rel)

    now_bullets = result.get("now_live_bullets") or []
    if now_bullets:
        update_now_live_state(now_bullets)

    log.info(
        "applied extraction for %s (episode=%s, topics=%d, now=%d)",
        conv_id,
        episode_rel,
        len(result.get("topic_updates", [])),
        len(now_bullets),
    )


def read_new_turns(transcript_path: Path, after_step: int) -> list[TranscriptTurn]:
    """
    Read user and assistant turns recorded after a given step.

    The transcript may be read while it is being written. An unparsable last
    line is left for the next run; an unparsable line elsewhere is skipped.
    Lines are split as bytes, because str.splitlines() also splits on
    characters such as U+2028 that are legal inside JSON strings.
    """
    turns = []
    raw_lines = [line for line in transcript_path.read_bytes().splitlines() if line.strip()]
    for line_index, raw_line in enumerate(raw_lines):
        try:
            record = json.loads(raw_line)
        except ValueError:
            if line_index < len(raw_lines) - 1:
                log.warning("skipping corrupt line in %s", transcript_path)
            continue

        step_index = int(record.get("step_index", -1))
        if step_index <= after_step:
            continue

        record_type = record.get("type", "")
        content = (record.get("content") or "").strip()
        if not content:
            continue

        if record_type == "USER_INPUT":
            cleaned = extract_user_request(content)
            if cleaned:
                turns.append(
                    TranscriptTurn(
                        step_index=step_index,
                        role="user",
                        created_at=record.get("created_at", ""),
                        text=truncate_text(cleaned, MAX_TURN_CHARS),
                    )
                )
        elif record_type == "PLANNER_RESPONSE":
            turns.append(
                TranscriptTurn(
                    step_index=step_index,
                    role="assistant",
                    created_at=record.get("created_at", ""),
                    text=truncate_text(content, MAX_TURN_CHARS),
                )
            )

    return turns


def extract_user_request(content: str) -> str:
    matches = USER_REQUEST_RE.findall(content)
    if matches:
        return "\n".join(m.strip() for m in matches if m.strip())

    return content.strip()


def truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text

    return text[:limit].rstrip() + " [truncated]"


def build_extraction_prompt(
    conv_id: str,
    turns: list[TranscriptTurn],
    relevant_excerpts: str = "",
) -> str:
    now_text = NOW_PATH.read_text().strip() if NOW_PATH.exists() else "(empty)"
    topics_catalog = format_topics_catalog()
    dialogue = TURN_SEPARATOR.join(format_turn(t) for t in turns)
    excerpts_block = (
        f"Relevant excerpts from existing L1 topics:\n{relevant_excerpts}\n\n"
        if relevant_excerpts
        else ""
    )

    return (
        "You are a background dry-index distiller for a local AI memory store.\n"
        "You are an off-policy navigator (not the main agent's first-person voice): keep entries factual, "
        "telegraphic, and verifiable — the main agent writes any first-person reflections directly.\n"
        "Match the language of the conversation slice (or English if mixed).\n"
        "Rules:\n"
        "- SLICE-ONLY (no re-narration): capture ONLY what actually happened in this transcript slice. "
        "Do not pad by repeating facts already present in NOW.md, relevant topic excerpts, or older history.\n"
        "- AS-OF vantage: preserve what was known, decided, or still open at this moment without hindsight.\n"
        "- LIVED vs. WITNESSED: clearly distinguish events that happened directly in this session from "
        "external or imported records (always attribute external sources explicitly).\n"
        "- Concrete fidelity: keep exact file paths, verbatim user quotes, key decisions, and open questions.\n"
        "- Ignore transient small talk, debugging noise, or things already captured identically.\n"
        "- CORRECTIONS: only correct bullets marked <!-- agy:auto --> in relevant topic excerpts. "
        "If a fact changed, use `supersedes` with the exact `old_bullet` (omit marker and L2 link) and corrected `new_bullet` instead of appending a duplicate. "
        "Also provide an updated `description` if the topic summary changed.\n"
        "- If nothing durable happened in this slice, return skip=true.\n"
        "- Prefer updating existing L1 topic files listed below rather than inventing redundant new files.\n"
        "- Only populate now_live_bullets if current live state in NOW.md actually changed; otherwise return [].\n\n"
        f"Current NOW.md (L0):\n{now_text}\n\n"
        f"Existing L1 topic files:\n{topics_catalog}\n\n"
        f"{excerpts_block}"
        f"New transcript slice (conversation {conv_id}):\n{dialogue}\n"
    )


def retrieve_relevant_topic_excerpts(turns: list[TranscriptTurn]) -> str:
    """
    Retrieve bounded excerpts from existing L1 topics relevant to the slice.

    Uses the agy_recall semantic index when available and falls back to a
    lightweight lexical match over TOPICS_DIR so extraction still sees existing
    bullets without requiring the ONNX model.
    """
    if not TOPICS_DIR.exists():
        return ""

    topic_files = sorted(TOPICS_DIR.glob("*.md"))
    if not topic_files:
        return ""

    query = "\n".join(t.text for t in turns)[:4000]
    if not query.strip():
        return ""

    excerpts = retrieve_excerpts_via_index(query)
    if excerpts is None:
        excerpts = retrieve_excerpts_lexically(query, topic_files)

    return format_relevant_excerpts(excerpts)


def retrieve_excerpts_via_index(query: str) -> list[tuple[str, str, str]] | None:
    try:
        import agy_recall

        if not agy_recall.INDEX_PATH.exists():
            return None

        topics_root = TOPICS_DIR.resolve()
        with agy_recall.open_index(agy_recall.INDEX_PATH) as db:
            # A previous batch may have edited L1 since the last reindex.
            # Use on-disk lexical retrieval until the worker refreshes the index.
            indexed = {
                path: sha for path, sha in db.execute("SELECT path, sha FROM files")
                if Path(path).parent == topics_root
            }
            current = {
                str(path): agy_recall.index_signature(path.read_text())
                for path in agy_recall.find_memory_files(topics_root)
            }
            if not indexed or indexed != current:
                return None

            embedder = agy_recall.load_embedder()
            hits = agy_recall.recall(
                db,
                embedder,
                query,
                scopes=agy_recall.ALWAYS_ACTIVE_SCOPES,
                top_k=RELEVANT_TOPICS_TOP_K * 2,
                threshold=RELEVANT_TOPICS_THRESHOLD,
                exclude=set(),
            )
    except Exception as e:
        log.debug("semantic topic excerpt lookup unavailable: %s", e)
        return None

    matched = [
        (hit.path.name, hit.heading, hit.body)
        for hit in hits
        if hit.path.resolve().parent == topics_root
    ]
    return matched[:RELEVANT_TOPICS_TOP_K]


def retrieve_excerpts_lexically(
    query: str,
    topic_files: list[Path],
) -> list[tuple[str, str, str]]:
    import agy_recall

    query_tokens = set(agy_recall.normalize_tokens(query))
    if not query_tokens:
        return []

    scored: list[tuple[int, str, str, str]] = []
    for path in topic_files:
        _, chunks = agy_recall.split_into_chunks(path.read_text())
        for chunk in chunks:
            doc_tokens = set(agy_recall.normalize_tokens(f"{path.stem} {chunk.heading} {chunk.body}"))
            overlap = len(query_tokens & doc_tokens)
            if overlap > 0:
                scored.append((overlap, path.name, chunk.heading, chunk.body))

    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [(name, heading, body) for _, name, heading, body in scored[:RELEVANT_TOPICS_TOP_K]]


def format_relevant_excerpts(excerpts: list[tuple[str, str, str]]) -> str:
    if not excerpts:
        return ""

    blocks: list[str] = []
    used_bytes = 0
    for filename, heading, body in excerpts:
        header = f"### topics/{filename}" + (f" § {heading}" if heading else "")
        block = f"{header}\n{body.strip()}"
        block_bytes = len(block.encode()) + 2
        if blocks and used_bytes + block_bytes > MAX_RELEVANT_EXCERPTS_BYTES:
            break
        if block_bytes > MAX_RELEVANT_EXCERPTS_BYTES:
            block = block.encode()[:MAX_RELEVANT_EXCERPTS_BYTES].decode("utf-8", errors="ignore")
        blocks.append(block)
        used_bytes += len(block.encode()) + 2

    return "\n\n".join(blocks)


def format_turn(turn: TranscriptTurn) -> str:
    return f"[step {turn.step_index} | {turn.role}] {turn.text}"


def format_topics_catalog() -> str:
    TOPICS_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for path in sorted(TOPICS_DIR.glob("*.md")):
        description = read_frontmatter_description(path.read_text())
        lines.append(f"- {path.name}: {description}")

    return "\n".join(lines) if lines else "(none yet)"


def invoke_agy_extractor(prompt: str, model: str) -> dict | None:
    env = os.environ.copy()
    env[EXTRACTOR_ENV_VAR] = "1"
    cmd = ["agy"]
    if model:
        cmd.extend(["--model", model])
    cmd.extend(
        [
            "--output-format",
            "json",
            "--json-schema",
            str(SCHEMA_PATH),
            "--disable-slash-commands",
            "--print",
            prompt,
        ]
    )
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            env=env,
            timeout=AGY_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        log.error("agy extractor timed out after %ds", AGY_TIMEOUT_SECONDS)
        return None
    except OSError as e:
        log.error("could not run agy extractor: %s", e)
        return None

    if proc.returncode != 0:
        log.error("agy extractor failed (rc=%d): %s", proc.returncode, proc.stderr.strip()[:500])
        return None

    return parse_agy_json_output(proc.stdout)


def parse_agy_json_output(raw_stdout: str) -> dict | None:
    text = raw_stdout.strip()
    if not text:
        log.error("agy extractor returned empty stdout")
        return None

    try:
        envelope = json.loads(text)
    except json.JSONDecodeError as e:
        log.error("failed to parse agy stdout as JSON: %s | raw=%r", e, text[:300])
        return None

    if isinstance(envelope, dict) and "skip" in envelope and "topic_updates" in envelope:
        return envelope

    for key in ("structured_output", "result", "response", "text", "output", "content"):
        inner = envelope.get(key) if isinstance(envelope, dict) else None
        if isinstance(inner, dict) and "skip" in inner:
            return inner

        if isinstance(inner, str):
            try:
                parsed = json.loads(inner)
                if isinstance(parsed, dict) and "skip" in parsed:
                    return parsed
            except json.JSONDecodeError:
                continue

    log.error(
        "unexpected agy JSON envelope keys: %s",
        list(envelope.keys()) if isinstance(envelope, dict) else type(envelope),
    )
    return None


def write_episode(
    conv_id: str,
    transcript: Path,
    turns: list[TranscriptTurn],
    episode: dict | None,
) -> str | None:
    if not episode:
        return None

    bullets = [b.strip() for b in episode.get("bullets", []) if b.strip()]
    if not bullets:
        return None

    EPISODES_DIR.mkdir(parents=True, exist_ok=True)
    date_prefix = datetime.now().strftime("%Y-%m-%d")
    slug = sanitize_slug(episode.get("slug", "session"))
    filename = f"{date_prefix}-{slug}.md"
    path = EPISODES_DIR / filename
    step_range = f"{turns[0].step_index}-{turns[-1].step_index}"
    title = episode.get("title", slug).strip()
    summary = episode.get("summary", "").strip()

    body_lines = [
        f"\n## {title} (steps {step_range})",
        f"- **Source:** `conversation://{conv_id}` · `{transcript}` (steps `{step_range}`)",
    ]
    if summary:
        body_lines.append(f"- **Summary:** {summary}")
    for bullet in bullets:
        body_lines.append(f"- {bullet}")
    body_block = "\n".join(body_lines) + "\n"

    if path.exists():
        path.write_text(path.read_text().rstrip() + "\n" + body_block)
    else:
        header = (
            f"---\n"
            f"name: {date_prefix}-{slug}\n"
            f"description: {summary or title}\n"
            f"---\n\n"
            f"# {title} ({date_prefix})\n"
        )
        path.write_text(header + body_block)

    return f"episodes/{filename}"


def apply_topic_update(topic: dict, episode_rel: str | None) -> None:
    bullets = [b.strip() for b in topic.get("bullets", []) if b.strip()]
    supersedes = [
        item
        for item in topic.get("supersedes", [])
        if isinstance(item, dict)
        and (item.get("old_bullet") or "").strip()
        and (item.get("new_bullet") or "").strip()
    ]
    raw_filename = topic.get("filename", "").strip()
    stem = sanitize_slug(Path(raw_filename).stem or topic.get("name", "misc"))
    path = TOPICS_DIR / f"{stem}.md"
    name = sanitize_slug(topic.get("name", "") or stem)
    description = " ".join(topic.get("description", "").splitlines()).strip()
    heading = topic.get("section_heading", "").strip()
    original = path.read_text() if path.exists() else None
    if original is None:
        if not bullets and not supersedes:
            return
        text = (
            f"---\nname: {name}\ndescription: {description or name}\n---\n\n"
            f"# {heading or name}\n"
        )
    else:
        text = update_frontmatter_description(original, description) if description else original

    today = datetime.now().strftime("%Y-%m-%d")

    def render(fact: str) -> str:
        line = f"- [{today}] {fact} {AUTO_MARKER}"
        if episode_rel:
            line += f" **Detail (L2):** `{episode_rel}`"
        return line

    for item in supersedes:
        old = item["old_bullet"]
        new = strip_bullet_date(" ".join(item["new_bullet"].splitlines()))
        if not new or new == strip_bullet_date(old):
            continue
        text, replaced = replace_auto_extracted_bullet(text, old, render(new))
        if not replaced:
            log.warning("supersedes had no unique automatic match in %s: %r", path.name, old)
            bullets.append(new)

    known = {
        strip_bullet_date(line) for line in text.splitlines() if line.startswith("- ")
    }
    additions = []
    for bullet in bullets:
        fact = strip_bullet_date(" ".join(bullet.splitlines()))
        if fact and fact not in known:
            additions.append(render(fact))
            known.add(fact)

    if additions:
        if original is not None and heading:
            additions.insert(0, f"## {heading}")
        text = text.rstrip("\n") + "\n\n" + "\n".join(additions) + "\n"

    if text != original:
        TOPICS_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def strip_bullet_date(text: str) -> str:
    cleaned = AUTO_SUFFIX_RE.sub("", text.strip())
    if cleaned.startswith("- "):
        cleaned = cleaned[2:].strip()

    return BULLET_DATE_RE.sub("", cleaned).strip()


def update_frontmatter_description(text: str, description: str) -> str:
    """Update the YAML frontmatter `description:` field if frontmatter is present."""
    if not text.startswith("---\n"):
        return text

    end = text.find("\n---", 4)
    if end == -1:
        return text

    frontmatter = text[4:end]
    desc_re = re.compile(r"^description:[ \t]*.*$", re.MULTILINE)
    if desc_re.search(frontmatter):
        updated_fm = desc_re.sub(lambda _: f"description: {description}", frontmatter, count=1)
    else:
        updated_fm = f"{frontmatter}\ndescription: {description}"

    return f"---\n{updated_fm}{text[end:]}"


def replace_auto_extracted_bullet(
    text: str,
    old_bullet: str,
    new_bullet: str,
) -> tuple[str, bool]:
    """Only a uniquely matched, explicitly owned line can be replaced."""
    target = strip_bullet_date(old_bullet)
    lines = text.splitlines(keepends=True)
    matches = [
        i for i, line in enumerate(lines)
        if line.startswith("- ") and strip_bullet_date(line) == target
    ]
    if not target or len(matches) != 1:
        return text, False

    idx = matches[0]
    if not AUTO_SUFFIX_RE.search(lines[idx].rstrip()):
        return text, False
    lines[idx] = new_bullet + ("\n" if lines[idx].endswith("\n") else "")
    return "".join(lines), True


def extract_pins_section(text: str) -> str:
    """
    Preserve an existing `## Pinned` section from NOW.md across live-state refreshes.
    """
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith(PIN_HEADING_PREFIXES):
            start = i
            break

    if start is None:
        return ""

    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].startswith("## "):
            end = j
            break

    return "\n".join(lines[start:end]).strip()


def update_now_live_state(live_bullets: list[str]) -> None:
    cleaned = [b.strip().lstrip("- ").strip() for b in live_bullets if b.strip()]
    if not cleaned:
        return

    existing_pins = extract_pins_section(NOW_PATH.read_text()) if NOW_PATH.exists() else ""
    live_section = "\n".join(f"- {b}" for b in cleaned)
    map_block = render_topic_map_block()
    parts = [
        "# NOW — session orientation (L0)",
        f"## Live state\n{live_section}",
    ]
    if existing_pins:
        parts.append(existing_pins)
    parts.append(f"## Topic map (L1)\n{map_block}")
    NOW_PATH.write_text("\n\n".join(parts) + "\n")


def rebuild_topic_map() -> None:
    """Regenerate the auto-generated L1 topic map section inside NOW.md."""
    map_block = render_topic_map_block()
    if not NOW_PATH.exists():
        NOW_PATH.write_text(
            "# NOW — session orientation (L0)\n\n"
            "## Live state\n"
            "- (empty)\n\n"
            "## Topic map (L1)\n"
            f"{map_block}\n"
        )
        return

    text = NOW_PATH.read_text()
    pattern = re.compile(
        rf"{re.escape(MAP_START_MARKER)}.*?{re.escape(MAP_END_MARKER)}",
        re.DOTALL,
    )
    if pattern.search(text):
        updated = pattern.sub(map_block, text)
    else:
        updated = text.rstrip() + f"\n\n## Topic map (L1)\n{map_block}\n"

    NOW_PATH.write_text(updated)


def render_topic_map_block() -> str:
    TOPICS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(TOPICS_DIR.glob("*.md")):
        description = read_frontmatter_description(path.read_text())
        rows.append(f"- `topics/{path.name}` — {description}")

    body = "\n".join(rows) if rows else "- (no topics yet)"
    return f"{MAP_START_MARKER}\n{body}\n{MAP_END_MARKER}"


def read_frontmatter_description(text: str) -> str:
    if not text.startswith("---\n"):
        return ""

    end = text.find("\n---", 4)
    if end == -1:
        return ""

    match = re.search(r"^description:[ \t]*(.*)$", text[4:end], re.MULTILINE)
    return match.group(1).strip().strip("\"'") if match else ""


def sanitize_slug(raw: str) -> str:
    slug = SAFE_SLUG_RE.sub("-", raw.lower().strip()).strip("-")
    return slug[:60] or "memory"


def reindex_recall() -> None:
    env = os.environ.copy()
    env[EXTRACTOR_ENV_VAR] = "1"
    proc = subprocess.run(
        [sys.executable, str(RECALL_SCRIPT), "index"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        log.error("agy_recall index failed: %s", proc.stderr.strip())
    else:
        log.info("agy_recall index: %s", proc.stdout.strip())


def load_state() -> dict:
    if not STATE_PATH.exists():
        return {}

    return json.loads(STATE_PATH.read_text())


def save_conversation_entry(conv_id: str, entry: dict) -> None:
    """
    Save one conversation's progress over the current state on disk.

    Re-reads the state under a dedicated state lock so that conversations
    recorded by the Stop hook while the worker was running are kept without racing.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_PATH.with_suffix(".lock"), "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        state = load_state()
        state[conv_id] = entry
        save_state(state)


def save_state(state: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = STATE_PATH.with_suffix(f".{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    tmp_path.replace(STATE_PATH)


@dataclass
class TranscriptTurn:
    step_index: int
    role: str
    created_at: str
    text: str


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        log.error("%s", e)
        print(f"memory_extractor: {e}", file=sys.stderr)
        sys.exit(1)
