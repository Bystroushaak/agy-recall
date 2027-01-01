"""
Associative recall over markdown memory files for Antigravity.

Markdown memories are split into paragraph chunks, embedded with a small
multilingual ONNX model, and stored in a local SQLite index under
~/.cache/agy-recall/. On each new user prompt, the closest unseen chunks above
a similarity threshold are injected as a systemMessage via PreInvocation.
"""

from __future__ import annotations

import os
import re
import sys
import json
import math
import time
import hashlib
import sqlite3
import tomllib
import argparse
import functools
import unicodedata
import numpy as np
from pathlib import Path
from datetime import date
from dataclasses import dataclass
from collections.abc import Callable

SKILL_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SKILL_DIR / "sources.toml"
NOW_PATH = Path.home() / ".gemini" / "config" / "memory" / "NOW.md"
EPISODES_DIR = Path.home() / ".gemini" / "config" / "memory" / "episodes"
CACHE_DIR = Path.home() / ".cache" / "agy-recall"
INDEX_PATH = CACHE_DIR / "index.sqlite"
SHOWN_DIR = CACHE_DIR / "shown"
LOCAL_MODEL_DIR = CACHE_DIR / "models" / "paraphrase-multilingual-MiniLM-L12-v2-onnx-Q"
SHARED_MODEL_DIR = (
    Path.home()
    / ".cache"
    / "recall"
    / "models"
    / "paraphrase-multilingual-MiniLM-L12-v2-onnx-Q"
)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

ALWAYS_ACTIVE_SCOPES = {"local", "global"}
IGNORED_FILES = {"MEMORY.md", "NOW.md"}
EXTRACTOR_ENV_VAR = "AGY_MEMORY_EXTRACTOR"
CHUNK_FORMAT_VERSION = "2"
MIN_CHUNK_CHARS = 300
MAX_CHUNK_CHARS = 1200
SHOWN_RETENTION_SECONDS = 14 * 24 * 3600
RARE_EXACT_IDF_MIN = 0.85
RARE_EXACT_SCALE = 0.62
SUPPORT_IDF_MIN = 0.45
SUPPORT_SINGLE_CAP = 0.08
SUPPORT_MULTI_CAP = 0.24
PIN_WARNING_DAYS = 3
PIN_HEADING_PREFIXES = ("## pinned", "## připnuté", "## pripnute")
PIN_TTL_RE = re.compile(r"\[ttl:\s*(\d{4}-\d{2}-\d{2})\]")
EPISODE_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-(.+)\.md$")

Embedder = Callable[[list[str]], np.ndarray]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Update the index from the memory sources.")
    commands.add_parser("hook-session", help="SessionStart hook: update index and inject NOW.md.")
    commands.add_parser(
        "hook-invocation",
        help="PreInvocation hook: inject associative recollections for a new prompt.",
    )
    query = commands.add_parser("query", help="Show the closest chunks for a text.")
    query.add_argument("text")
    timeline = commands.add_parser(
        "timeline",
        help="Dry chronological index of L2 episodes (navigation, not memory).",
    )
    timeline.add_argument("--from", dest="date_from", default="", help="Start date YYYY-MM-DD.")
    timeline.add_argument("--to", dest="date_to", default="", help="End date YYYY-MM-DD.")
    timeline.add_argument("--limit", type=int, default=30, help="Maximum rows (default: 30).")
    ep_search = commands.add_parser(
        "search-episodes",
        help="Lexical search over L2 episodes dry index.",
    )
    ep_search.add_argument("text")
    ep_search.add_argument("--limit", type=int, default=15, help="Maximum hits (default: 15).")
    ep_recall = commands.add_parser(
        "recall",
        help="Transiently read one L2 episode with provenance header.",
    )
    ep_recall.add_argument("ref", help="Episode filename, stem, or substring slug.")
    args = parser.parse_args()

    if args.command == "timeline":
        run_timeline(args.date_from, args.date_to, args.limit)
        return

    if args.command == "search-episodes":
        run_search_episodes(args.text, args.limit)
        return

    if args.command == "recall":
        run_recall_episode(args.ref)
        return

    config = load_config(CONFIG_PATH)
    if args.command == "index":
        run_index(config)
    elif args.command == "hook-session":
        run_session_hook(config)
    elif args.command == "hook-invocation":
        run_invocation_hook(config, json.load(sys.stdin))
    elif args.command == "query":
        run_query(config, args.text)


def load_config(path: Path) -> Config:
    raw = tomllib.loads(path.read_text())
    sources = [
        MemorySource(scope=entry["scope"], directory=Path(entry["path"]).expanduser())
        for entry in raw["source"]
    ]
    return Config(
        threshold=raw["threshold"],
        top_k=raw["top_k"],
        min_prompt_chars=raw["min_prompt_chars"],
        sources=sources,
    )


def run_index(config: Config) -> None:
    with open_index(INDEX_PATH) as db:
        report = update_index(db, config.sources, load_embedder)

    print(f"embedded {report.embedded_files} files, removed {report.removed_files}")


def run_session_hook(config: Config) -> None:
    if os.environ.get(EXTRACTOR_ENV_VAR) == "1":
        print("{}")
        return

    with open_index(INDEX_PATH) as db:
        update_index(db, config.sources, load_embedder)

    forget_old_sessions(SHOWN_DIR, SHOWN_RETENTION_SECONDS)
    if not NOW_PATH.exists():
        print("{}")
        return

    now_text = NOW_PATH.read_text().strip()
    if not now_text:
        print("{}")
        return

    pin_warnings = collect_pin_warnings(now_text)
    if pin_warnings:
        warning_block = "\n".join(f"- {w}" for w in pin_warnings)
        now_text = f"{now_text}\n\n## Pin warnings (TTL)\n{warning_block}"

    output = {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": now_text,
                }
            }
        ]
    }
    print(json.dumps(output, ensure_ascii=False))


def run_invocation_hook(config: Config, event: dict) -> None:
    """
    Answer an Antigravity PreInvocation hook event with recalled memories.

    Runs only once per distinct user prompt in a conversation so tool-loop
    re-invocations pay no embedding cost.

    Args:
        config: Thresholds and memory sources.
        event: The camelCase JSON payload Antigravity writes to stdin.
    """
    if os.environ.get(EXTRACTOR_ENV_VAR) == "1":
        print("{}")
        return

    prompt = event.get("lastUserInput", "").strip()
    conversation_id = event.get("conversationId", "default")
    if len(prompt) < config.min_prompt_chars or prompt.startswith("/"):
        print("{}")
        return

    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
    state_path = SHOWN_DIR / f"{conversation_id}.json"
    state = read_conversation_state(state_path)
    if state.last_prompt_sha == prompt_sha:
        print("{}")
        return

    with open_index(INDEX_PATH) as db:
        update_index(db, config.sources, load_embedder)
        recollections = recall(
            db,
            load_embedder(),
            prompt,
            scopes=ALWAYS_ACTIVE_SCOPES,
            top_k=config.top_k,
            threshold=config.threshold,
            exclude=state.shown_chunk_keys,
        )

    new_shown = state.shown_chunk_keys | {r.chunk_key for r in recollections}
    write_conversation_state(
        state_path,
        ConversationState(shown_chunk_keys=new_shown, last_prompt_sha=prompt_sha),
    )

    if not recollections:
        print("{}")
        return

    context = render_recollections(recollections, config.threshold)
    output = {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": context,
                }
            }
        ]
    }
    print(json.dumps(output, ensure_ascii=False))


def run_query(config: Config, text: str) -> None:
    with open_index(INDEX_PATH) as db:
        update_index(db, config.sources, load_embedder)
        recollections = recall(
            db,
            load_embedder(),
            text,
            scopes={source.scope for source in config.sources},
            top_k=config.top_k * 3,
            threshold=0.0,
            exclude=set(),
        )

    for r in recollections:
        marker = "*" if r.similarity >= config.threshold else " "
        print(f"{marker} {r.similarity:.3f} {r.path.name} | {r.body[:100]!r}")


def collect_pin_warnings(now_text: str, today: date | None = None) -> list[str]:
    """
    Return loud warnings for pins in `## Pinned` whose TTL expired or nears expiry.
    """
    current = today or date.today()
    in_pins = False
    warnings = []
    for raw_line in now_text.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            in_pins = line.lower().startswith(PIN_HEADING_PREFIXES)
            continue

        if not in_pins or not line.startswith("- "):
            continue

        match = PIN_TTL_RE.search(line)
        if not match:
            continue

        try:
            expiry = date.fromisoformat(match.group(1))
        except ValueError:
            continue

        days_left = (expiry - current).days
        if days_left < 0:
            warnings.append(f"EXPIRED pin ({expiry.isoformat()}): {line[2:]}")
        elif days_left <= PIN_WARNING_DAYS:
            warnings.append(
                f"Pin expiring soon (in {days_left}d, {expiry.isoformat()}): {line[2:]}"
            )

    return warnings


def list_episodes(
    episodes_dir: Path | None = None,
    date_from: str = "",
    date_to: str = "",
) -> list[EpisodeEntry]:
    directory = episodes_dir or EPISODES_DIR
    if not directory.exists():
        return []

    entries = []
    for path in sorted(directory.glob("*.md"), reverse=True):
        match = EPISODE_DATE_RE.match(path.name)
        ep_date = match.group(1) if match else ""
        if date_from and ep_date and ep_date < date_from:
            continue

        if date_to and ep_date and ep_date > date_to:
            continue

        text = path.read_text()
        description, _ = split_into_chunks(text)
        entries.append(
            EpisodeEntry(
                date=ep_date or "unknown",
                stem=path.stem,
                path=path,
                description=description or path.stem,
                chars=len(text),
            )
        )

    return entries


def run_timeline(date_from: str, date_to: str, limit: int) -> None:
    entries = list_episodes(date_from=date_from, date_to=date_to)[:limit]
    if not entries:
        print("(no L2 episodes)")
        return

    for ep in entries:
        print(f"{ep.date} · {ep.stem} · ~{ep.chars // 4} tok · {ep.description}")


def search_episodes(
    query: str,
    episodes_dir: Path | None = None,
    limit: int = 15,
) -> list[tuple[int, EpisodeEntry, str]]:
    query_tokens = normalize_tokens(query)
    if not query_tokens:
        return []

    stems = [token_stem(t) for t in query_tokens]
    scored = []
    for ep in list_episodes(episodes_dir=episodes_dir):
        text = ep.path.read_text()
        doc_tokens = set(normalize_tokens(f"{ep.stem} {ep.description} {text}"))
        score = 0
        for tok, st in zip(query_tokens, stems):
            if tok in doc_tokens:
                score += 3
            elif st and any(dt.startswith(st) for dt in doc_tokens):
                score += 1

        if score == 0:
            continue

        snippet = ""
        for line in text.splitlines():
            clean = line.strip()
            if not clean or clean.startswith("---"):
                continue

            line_toks = set(normalize_tokens(clean))
            if any(
                t in line_toks or (st and any(lt.startswith(st) for lt in line_toks))
                for t, st in zip(query_tokens, stems)
            ):
                snippet = clean[:140]
                break

        scored.append((score, ep, snippet))

    scored.sort(key=lambda item: (item[0], item[1].date), reverse=True)
    return scored[:limit]


def run_search_episodes(query: str, limit: int) -> None:
    hits = search_episodes(query, limit=limit)
    if not hits:
        print("(no matches in L2 episodes)")
        return

    for score, ep, snippet in hits:
        print(f"[{score}] {ep.date} · {ep.stem} · {ep.description}")
        if snippet:
            print(f"    ↳ {snippet}")


def resolve_episode(ref: str, episodes_dir: Path | None = None) -> Path:
    directory = episodes_dir or EPISODES_DIR
    cleaned = ref.strip()
    if cleaned.startswith("episodes/"):
        cleaned = cleaned[len("episodes/") :]

    direct = directory / (cleaned if cleaned.endswith(".md") else f"{cleaned}.md")
    if direct.exists():
        return direct

    matches = (
        sorted(p for p in directory.glob("*.md") if cleaned.lower() in p.name.lower())
        if directory.exists()
        else []
    )
    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        names = ", ".join(p.stem for p in matches[:5])
        raise ValueError(f"ambiguous episode ref {ref!r}: {names}")

    raise ValueError(f"episode not found: {ref!r}")


def run_recall_episode(ref: str) -> None:
    path = resolve_episode(ref)
    text = path.read_text().strip()
    approx_tokens = len(text) // 4
    shown_path = str(path).replace(str(Path.home()), "~", 1)
    print(
        f"[transient recall · {shown_path} · ~{approx_tokens} tok"
        " — rolls out; pin in NOW.md ## Pinned if durable]"
    )
    print()
    print(text)


def resolve_model_dir() -> Path | None:
    for candidate in (LOCAL_MODEL_DIR, SHARED_MODEL_DIR):
        if (candidate / "model_optimized.onnx").exists():
            return candidate

    return None


@functools.cache
def load_embedder() -> Embedder:
    """
    Load the ONNX embedding model once and return a unit-vector embedder.

    Uses a pre-downloaded local ONNX directory when present; otherwise lets
    fastembed download and cache the model under ~/.cache/agy-recall/models/.
    """
    from fastembed import TextEmbedding

    model_dir = resolve_model_dir()
    if model_dir is not None:
        model = TextEmbedding(MODEL_NAME, specific_model_path=str(model_dir))
    else:
        models_cache = CACHE_DIR / "models"
        models_cache.mkdir(parents=True, exist_ok=True)
        model = TextEmbedding(MODEL_NAME, cache_dir=str(models_cache))

    def embed(texts: list[str]) -> np.ndarray:
        vectors = np.array(list(model.embed(texts)), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    return embed


def index_signature(text: str) -> str:
    digest = hashlib.sha256(text.encode()).hexdigest()
    return f"{CHUNK_FORMAT_VERSION}:{digest}"


def update_index(
    db: sqlite3.Connection,
    sources: list[MemorySource],
    get_embedder: Callable[[], Embedder],
) -> IndexReport:
    """
    Re-embed memory files whose content changed and drop files that vanished.

    Args:
        db: Open SQLite index.
        sources: Directories to index, each with its scope.
        get_embedder: Lazy embedder factory, called only when files changed.

    Returns:
        Counts of embedded and removed files.
    """
    known = dict(db.execute("SELECT path, sha FROM files"))
    present = {}
    changed = []
    for source in sources:
        if not source.directory.exists():
            continue

        for path in find_memory_files(source.directory):
            text = path.read_text()
            sha = index_signature(text)
            present[str(path)] = sha
            if known.get(str(path)) != sha:
                changed.append((path, source.scope, sha, text))

    removed = known.keys() - present.keys()
    for path in removed:
        db.execute("DELETE FROM chunks WHERE path = ?", (path,))
        db.execute("DELETE FROM files WHERE path = ?", (path,))

    for path, scope, sha, text in changed:
        store_file(db, get_embedder(), path, scope, sha, text)

    db.commit()
    return IndexReport(embedded_files=len(changed), removed_files=len(removed))


def find_memory_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.glob("*.md") if p.name not in IGNORED_FILES)


def store_file(
    db: sqlite3.Connection,
    embedder: Embedder,
    path: Path,
    scope: str,
    sha: str,
    text: str,
) -> None:
    description, chunks = split_into_chunks(text)
    inputs = [f"{path.stem}: {description}\n{c.heading}\n{c.body}" for c in chunks]
    vectors = embedder(inputs) if inputs else np.empty((0, 0), dtype=np.float32)

    db.execute("DELETE FROM chunks WHERE path = ?", (str(path),))
    db.executemany(
        "INSERT INTO chunks (path, heading, body, vector) VALUES (?, ?, ?, ?)",
        [(str(path), c.heading, c.body, v.tobytes()) for c, v in zip(chunks, vectors)],
    )
    db.execute(
        "INSERT OR REPLACE INTO files (path, scope, sha) VALUES (?, ?, ?)",
        (str(path), scope, sha),
    )


def split_into_chunks(text: str) -> tuple[str, list[Chunk]]:
    """
    Split a markdown memory file into paragraph-sized chunks.

    Args:
        text: Whole file including optional YAML frontmatter.

    Returns:
        Frontmatter description and list of body chunks.
    """
    description, body = split_frontmatter(text)
    chunks: list[Chunk] = []
    heading = ""
    pending: list[str] = []

    for kind, content in iter_markdown_blocks(body):
        if kind == "heading":
            chunks.extend(flush_pending(pending, heading))
            heading = content
            continue

        for piece in cut_long_paragraph(content):
            if sum(len(p) for p in pending) + len(piece) > MAX_CHUNK_CHARS:
                chunks.extend(flush_pending(pending, heading))
            pending.append(piece)
            if sum(len(p) for p in pending) >= MIN_CHUNK_CHARS:
                chunks.extend(flush_pending(pending, heading))

    chunks.extend(flush_pending(pending, heading))
    return description, chunks


def iter_markdown_blocks(body: str) -> list[tuple[str, str]]:
    """
    Break markdown body into heading and text blocks without requiring blank lines.

    Top-level bullet items become separate blocks so dense lists are not merged
    into a single diluted chunk.
    """
    blocks: list[tuple[str, str]] = []
    current: list[str] = []

    def flush_current() -> None:
        if current:
            blocks.append(("text", "\n".join(current).strip()))
            current.clear()

    for raw_line in body.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            flush_current()
            continue

        if re.match(r"^#+\s+", stripped):
            flush_current()
            blocks.append(("heading", stripped.lstrip("#").strip()))
            continue

        if re.match(r"^[-*]\s+", raw_line):
            flush_current()
            current.append(raw_line.rstrip())
            continue

        current.append(raw_line.rstrip())

    flush_current()
    return blocks


def split_frontmatter(text: str) -> tuple[str, str]:
    if not text.startswith("---\n"):
        return "", text

    end = text.find("\n---", 4)
    if end == -1:
        return "", text

    frontmatter = text[4:end]
    match = re.search(r"^description:[ \t]*(.*)$", frontmatter, re.MULTILINE)
    description = match.group(1).strip().strip("\"'") if match else ""
    return description, text[end + 4 :]


def flush_pending(pending: list[str], heading: str) -> list[Chunk]:
    if not pending:
        return []

    chunk = Chunk(heading=heading, body="\n\n".join(pending))
    pending.clear()
    return [chunk]


def cut_long_paragraph(paragraph: str) -> list[str]:
    if len(paragraph) <= MAX_CHUNK_CHARS:
        return [paragraph]

    pieces = []
    current = ""
    for line in paragraph.splitlines():
        if current and len(current) + len(line) + 1 > MAX_CHUNK_CHARS:
            pieces.append(current)
            current = ""
        current = f"{current}\n{line}" if current else line

    if current:
        pieces.append(current)
    return pieces


def recall(
    db: sqlite3.Connection,
    embedder: Embedder,
    text: str,
    scopes: set[str],
    top_k: int,
    threshold: float,
    exclude: set[str],
) -> list[Recollection]:
    """
    Find stored chunks closest to a query text.

    Args:
        db: Open SQLite index.
        embedder: Unit-vector embedder.
        text: Prompt or query string.
        scopes: Active scopes to search.
        top_k: Maximum number of chunks to return.
        threshold: Minimum cosine similarity.
        exclude: Keys (see `chunk_key`) of chunks already shown in this conversation.

    Returns:
        Matching chunks sorted by descending similarity.
    """
    placeholders = ",".join("?" * len(scopes))
    rows = db.execute(
        "SELECT c.path, c.heading, c.body, c.vector FROM chunks c"
        f" JOIN files f ON f.path = c.path WHERE f.scope IN ({placeholders})",
        sorted(scopes),
    ).fetchall()
    rows = [row for row in rows if chunk_key(*row[:3]) not in exclude]
    if not rows:
        return []

    matrix = np.stack([np.frombuffer(row[3], dtype=np.float32) for row in rows])
    dense_scores = matrix @ embedder([text])[0]
    rare_scores, support_boosts = compute_lexical_signals(text, rows)
    similarities = np.minimum(1.0, np.maximum(dense_scores + support_boosts, rare_scores))
    best = np.argsort(-similarities)[:top_k]
    return [
        Recollection(
            chunk_key=chunk_key(*rows[i][:3]),
            path=Path(rows[i][0]),
            heading=rows[i][1],
            body=rows[i][2],
            similarity=float(similarities[i]),
        )
        for i in best
        if similarities[i] >= threshold
    ]


def chunk_key(path: str, heading: str, body: str) -> str:
    """
    Identify a chunk by its content, so an edited chunk counts as unseen.

    SQLite row IDs do not work for this: they are reused after a file is re-indexed.
    """
    return hashlib.sha256("\0".join((path, heading, body)).encode()).hexdigest()


def compute_lexical_signals(query: str, rows: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute accent-insensitive rare-term scores and multi-term support boosts.

    Rare exact terms (proper nouns, jargon) can surface a chunk on their own,
    while ordinary content words only add a bounded boost on top of dense cosine
    similarity so casual prompts do not trigger false positives.
    """
    query_tokens = sorted(set(normalize_tokens(query)))
    doc_count = len(rows)
    rare_scores = np.zeros(doc_count, dtype=np.float32)
    support_boosts = np.zeros(doc_count, dtype=np.float32)
    if not query_tokens or doc_count == 0:
        return rare_scores, support_boosts

    doc_tokens_list = [
        set(normalize_tokens(f"{Path(row[0]).stem} {row[1]} {row[2]}")) for row in rows
    ]
    max_idf = math.log(doc_count + 1)
    if max_idf <= 0.0:
        return rare_scores, support_boosts

    per_doc_hits: list[list[float]] = [[] for _ in range(doc_count)]
    for token in query_tokens:
        exact_hits = [i for i, toks in enumerate(doc_tokens_list) if token in toks]
        stem = token_stem(token)
        stem_hits = (
            [
                i
                for i, toks in enumerate(doc_tokens_list)
                if token not in toks and any(t.startswith(stem) for t in toks)
            ]
            if stem
            else []
        )

        df = len(exact_hits) + len(stem_hits)
        if df == 0:
            continue

        idf_norm = math.log((doc_count + 1) / (df + 1)) / max_idf
        if idf_norm < SUPPORT_IDF_MIN:
            continue

        if len(token) >= 5 and idf_norm >= RARE_EXACT_IDF_MIN:
            rare_score = RARE_EXACT_SCALE * idf_norm
            for i in exact_hits:
                if rare_score > rare_scores[i]:
                    rare_scores[i] = rare_score

        for i in exact_hits:
            per_doc_hits[i].append(0.16 * idf_norm)
        for i in stem_hits:
            per_doc_hits[i].append(0.11 * idf_norm)

    for i, hits in enumerate(per_doc_hits):
        if not hits:
            continue

        if len(hits) == 1:
            support_boosts[i] = min(SUPPORT_SINGLE_CAP, hits[0])
            continue

        support_boosts[i] = min(SUPPORT_MULTI_CAP, sum(hits))

    return rare_scores, support_boosts


def normalize_tokens(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.findall(r"[a-z0-9]{4,}", ascii_text)


def token_stem(token: str) -> str:
    if len(token) < 4:
        return ""

    if len(token) <= 5:
        return token[:-1]

    return token[:5]


def render_recollections(recollections: list[Recollection], threshold: float) -> str:
    header = f"Recalled from memory (associative, similarity >= {threshold:.2f};"
    lines = [f"{header} open the file for full context):"]
    for r in recollections:
        shown_path = str(r.path).replace(str(Path.home()), "~", 1)
        lines.append(f"\n- {shown_path} ({r.similarity:.2f})")
        if r.heading:
            lines.append(f"  § {r.heading}")
        lines.append(r.body)

    return "\n".join(lines)


def read_conversation_state(path: Path) -> ConversationState:
    if not path.exists():
        return ConversationState(shown_chunk_keys=set(), last_prompt_sha="")

    raw = json.loads(path.read_text())
    return ConversationState(
        shown_chunk_keys=set(raw.get("shown_chunk_keys", [])),
        last_prompt_sha=raw.get("last_prompt_sha", ""),
    )


def write_conversation_state(path: Path, state: ConversationState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "shown_chunk_keys": sorted(state.shown_chunk_keys),
        "last_prompt_sha": state.last_prompt_sha,
    }
    path.write_text(json.dumps(payload))


def forget_old_sessions(directory: Path, retention_seconds: int) -> None:
    if not directory.exists():
        return

    cutoff = time.time() - retention_seconds
    for path in directory.glob("*.json"):
        if path.stat().st_mtime < cutoff:
            path.unlink()


def open_index(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS files (
            path TEXT PRIMARY KEY,
            scope TEXT NOT NULL,
            sha TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL,
            heading TEXT NOT NULL,
            body TEXT NOT NULL,
            vector BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS chunks_path ON chunks (path);
        """)
    return db


@dataclass
class Config:
    threshold: float
    top_k: int
    min_prompt_chars: int
    sources: list[MemorySource]


@dataclass
class MemorySource:
    scope: str
    directory: Path


@dataclass
class Chunk:
    heading: str
    body: str


@dataclass
class IndexReport:
    embedded_files: int
    removed_files: int


@dataclass
class Recollection:
    chunk_key: str
    path: Path
    heading: str
    body: str
    similarity: float


@dataclass
class ConversationState:
    shown_chunk_keys: set[str]
    last_prompt_sha: str


@dataclass
class EpisodeEntry:
    date: str
    stem: str
    path: Path
    description: str
    chars: int


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        print(f"agy-recall: {e}", file=sys.stderr)
        sys.exit(1)
