"""
Tests for agy_recall and memory_extractor.
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path
from datetime import date

import agy_recall
import memory_extractor


def make_fake_embedder(mapping: dict[str, list[float]]):
    def embed(texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            vector = None
            for needle, vec in mapping.items():
                if needle in text:
                    vector = vec
                    break
            if vector is None:
                vector = [0.0, 0.0, 1.0]
            arr = np.array(vector, dtype=np.float32)
            rows.append(arr / np.linalg.norm(arr))
        return np.stack(rows)

    return embed


def test_split_into_chunks_reads_frontmatter_and_headings() -> None:
    text = (
        "---\n"
        "description: Test memory\n"
        "---\n\n"
        "# First section\n\n"
        "Paragraph one.\n\n"
        "# Second section\n\n"
        "Paragraph two.\n"
    )
    description, chunks = agy_recall.split_into_chunks(text)

    assert description == "Test memory"
    assert len(chunks) == 2
    assert chunks[0].heading == "First section"
    assert chunks[1].heading == "Second section"


def test_invocation_hook_injects_once_per_prompt(tmp_path: Path, monkeypatch, capsys) -> None:
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    (mem_dir / "tea.md").write_text("---\ndescription: Tea notes\n---\n\nGreen tea at 75C.")

    monkeypatch.setattr(agy_recall, "INDEX_PATH", tmp_path / "index.sqlite")
    monkeypatch.setattr(agy_recall, "SHOWN_DIR", tmp_path / "shown")
    embedder = make_fake_embedder({"Green tea": [1.0, 0.0, 0.0], "brew tea": [1.0, 0.0, 0.0]})
    monkeypatch.setattr(agy_recall, "load_embedder", lambda: embedder)

    config = agy_recall.Config(
        threshold=0.5,
        top_k=3,
        min_prompt_chars=5,
        sources=[agy_recall.MemorySource(scope="local", directory=mem_dir)],
    )
    event = {"conversationId": "conv-1", "lastUserInput": "how do I brew tea?"}

    agy_recall.run_invocation_hook(config, event)
    first = json.loads(capsys.readouterr().out)
    assert "injectSteps" in first
    msg = first["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Green tea at 75C." in msg

    agy_recall.run_invocation_hook(config, event)
    second = json.loads(capsys.readouterr().out)
    assert second == {}


def test_split_into_chunks_handles_headings_without_blank_lines_and_bullets() -> None:
    text = (
        "## First section\n"
        "- " + ("a" * 200) + "\n"
        "- " + ("b" * 200) + "\n"
        "## Second section\n"
        "- " + ("c" * 200) + "\n"
    )
    _, chunks = agy_recall.split_into_chunks(text)

    assert len(chunks) == 2
    assert chunks[0].heading == "First section"
    assert chunks[1].heading == "Second section"
    assert chunks[1].body.startswith("- ccc")


def test_recall_surfaces_rare_exact_term_when_dense_score_is_low(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    for i in range(120):
        (mem_dir / f"note_{i}.md").write_text(f"Ordinary filler note number {i} about work.")
    (mem_dir / "hardware.md").write_text("Custom photolithography stepper optics calibration log.")

    embedder = make_fake_embedder({"what do you remember": [1.0, 0.0, 0.0]})
    sources = [agy_recall.MemorySource(scope="local", directory=mem_dir)]
    with agy_recall.open_index(tmp_path / "index.sqlite") as db:
        agy_recall.update_index(db, sources, lambda: embedder)
        hits = agy_recall.recall(
            db,
            embedder,
            "what do you remember about photolithography",
            scopes={"local"},
            top_k=3,
            threshold=0.5,
            exclude=set(),
        )

    assert len(hits) == 1
    assert hits[0].path.name == "hardware.md"
    assert hits[0].similarity >= 0.5


def test_invocation_hook_skips_short_and_slash_prompts(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(agy_recall, "INDEX_PATH", tmp_path / "index.sqlite")
    monkeypatch.setattr(agy_recall, "SHOWN_DIR", tmp_path / "shown")
    config = agy_recall.Config(
        threshold=0.5,
        top_k=3,
        min_prompt_chars=12,
        sources=[],
    )

    for prompt in ("hi", "/compact"):
        agy_recall.run_invocation_hook(
            config,
            {"conversationId": "conv-2", "lastUserInput": prompt},
        )
        assert json.loads(capsys.readouterr().out) == {}


def test_collect_pin_warnings_flags_expired_and_near_expiry() -> None:
    now_text = (
        "# NOW\n\n"
        "## Live state\n"
        "- [ttl: 2026-01-01] Ignored outside pins section\n\n"
        "## Pinned\n"
        "- [ttl: 2026-12-09] Expired pin\n"
        "- [ttl: 2026-12-13] Soon expiring pin\n"
        "- [ttl: 2026-12-30] Fresh pin\n\n"
        "## Topic map (L1)\n"
    )
    warnings = agy_recall.collect_pin_warnings(now_text, today=date(2026, 12, 11))

    assert len(warnings) == 2
    assert "EXPIRED" in warnings[0]
    assert "Expired pin" in warnings[0]
    assert "in 2d" in warnings[1]
    assert "Soon expiring pin" in warnings[1]


def test_episodes_timeline_search_and_recall(tmp_path: Path, monkeypatch, capsys) -> None:
    ep_dir = tmp_path / "episodes"
    ep_dir.mkdir()
    (ep_dir / "2026-01-10-postgres-migration.md").write_text(
        "---\ndescription: Postgres 17 upgrade notes\n---\n\n# Postgres\n- pg_upgrade with link mode.\n"
    )
    (ep_dir / "2026-01-15-nix-flake.md").write_text(
        "---\ndescription: Dev shell flake cleanup\n---\n\n# Nix\n- Pinned nixpkgs revision.\n"
    )
    monkeypatch.setattr(agy_recall, "EPISODES_DIR", ep_dir)

    agy_recall.run_timeline("2026-01-12", "", 10)
    out = capsys.readouterr().out
    assert "2026-01-15-nix-flake" in out
    assert "postgres-migration" not in out

    agy_recall.run_search_episodes("pg_upgrade", 10)
    search_out = capsys.readouterr().out
    assert "2026-01-10-postgres-migration" in search_out

    agy_recall.run_recall_episode("postgres")
    recall_out = capsys.readouterr().out
    assert "[transient recall" in recall_out
    assert "pg_upgrade with link mode." in recall_out


def test_update_now_live_state_preserves_pins_section(tmp_path: Path, monkeypatch) -> None:
    now_path = tmp_path / "NOW.md"
    topics_dir = tmp_path / "topics"
    topics_dir.mkdir()
    now_path.write_text(
        "# NOW\n\n"
        "## Live state\n- Old\n\n"
        "## Pinned\n- [ttl: 2026-12-31] Keep this pin\n\n"
        "## Topic map (L1)\n"
    )
    monkeypatch.setattr(memory_extractor, "NOW_PATH", now_path)
    monkeypatch.setattr(memory_extractor, "TOPICS_DIR", topics_dir)

    memory_extractor.update_now_live_state(["New live bullet"])
    updated = now_path.read_text()

    assert "- New live bullet" in updated
    assert "## Pinned" in updated
    assert "- [ttl: 2026-12-31] Keep this pin" in updated


def write_transcript(path: Path, steps: int, text: str = "hello", tail: str = "") -> Path:
    lines = [
        json.dumps(
            {
                "step_index": i,
                "type": "USER_INPUT" if i % 10 == 0 else "PLANNER_RESPONSE",
                "content": text,
            }
        )
        for i in range(steps)
    ]
    path.write_text("\n".join(lines) + "\n" + tail)
    return path


def setup_extractor(tmp_path: Path, monkeypatch) -> list[str]:
    """Point the extractor at tmp_path, stub `agy`, and return the list of its prompts."""
    memory = tmp_path / "memory"
    memory.mkdir()
    cache = tmp_path / "cache"
    monkeypatch.setattr(memory_extractor, "TOPICS_DIR", memory / "topics")
    monkeypatch.setattr(memory_extractor, "EPISODES_DIR", memory / "episodes")
    monkeypatch.setattr(memory_extractor, "NOW_PATH", memory / "NOW.md")
    monkeypatch.setattr(memory_extractor, "CACHE_DIR", cache)
    monkeypatch.setattr(memory_extractor, "STATE_PATH", cache / "state.json")
    monkeypatch.setattr(memory_extractor, "LOCK_PATH", cache / "lock")
    monkeypatch.setattr(memory_extractor, "reindex_recall", lambda: None)
    monkeypatch.setattr(agy_recall, "INDEX_PATH", cache / "index.sqlite")
    prompts = []

    def fake_agy(prompt: str, model: str) -> dict:
        prompts.append(prompt)
        topic = {"filename": "a.md", "name": "a", "description": "A", "bullets": ["fact"]}
        return {"skip": False, "topic_updates": [topic], "now_live_bullets": []}

    monkeypatch.setattr(memory_extractor, "invoke_agy_extractor", fake_agy)
    return prompts


def test_failing_conversation_does_not_repeat_or_block_others(tmp_path: Path, monkeypatch) -> None:
    prompts = setup_extractor(tmp_path, monkeypatch)
    state = {}
    for name in ("first", "broken", "last"):
        transcript = write_transcript(tmp_path / f"{name}.jsonl", 60)
        state[name] = {"transcript_path": str(transcript), "last_step_index": -1}
    memory_extractor.save_state(state)

    original = memory_extractor.read_new_turns

    def read_or_fail(path: Path, after_step: int):
        if path.stem == "broken":
            raise RuntimeError("boom")
        return original(path, after_step)

    monkeypatch.setattr(memory_extractor, "read_new_turns", read_or_fail)
    for _ in range(3):
        memory_extractor.run_extraction(None, force=False, model="")

    assert len(prompts) == 2
    saved = memory_extractor.load_state()
    assert saved["first"]["last_step_index"] == 59
    assert saved["last"]["last_step_index"] == 59
    assert saved["broken"]["last_step_index"] == -1


def test_read_new_turns_tolerates_partial_and_corrupt_lines(tmp_path: Path) -> None:
    path = write_transcript(tmp_path / "t.jsonl", 2, tail='{"step_index": 2, "ty')
    assert [t.step_index for t in memory_extractor.read_new_turns(path, -1)] == [0, 1]

    record = {"step_index": 3, "type": "USER_INPUT", "content": "a\u2028b"}
    with path.open("a") as f:
        f.write("\n" + json.dumps(record, ensure_ascii=False) + "\n")
    assert [t.step_index for t in memory_extractor.read_new_turns(path, -1)] == [0, 1, 3]


def test_long_slice_is_split_into_prompts_that_fit(tmp_path: Path, monkeypatch) -> None:
    prompts = setup_extractor(tmp_path, monkeypatch)
    excerpts = memory_extractor.format_relevant_excerpts([("a.md", "Topic", "č" * 10000)])
    assert len(excerpts.encode()) <= memory_extractor.MAX_RELEVANT_EXCERPTS_BYTES
    monkeypatch.setattr(memory_extractor, "retrieve_relevant_topic_excerpts", lambda _: excerpts)
    transcript = write_transcript(tmp_path / "big.jsonl", 200, text="ř" * 1300)
    memory_extractor.save_state(
        {"big": {"transcript_path": str(transcript), "last_step_index": -1}}
    )

    memory_extractor.run_extraction(None, force=False, model="")

    assert len(prompts) > 1
    assert all(excerpts in prompt for prompt in prompts)
    assert all(len(p.encode()) <= memory_extractor.MAX_PROMPT_BYTES for p in prompts)
    joined = "".join(prompts)
    assert all(joined.count(f"[step {i} |") == 1 for i in range(200))
    assert memory_extractor.load_state()["big"]["last_step_index"] == 199


def test_edited_chunk_is_recalled_again_in_same_conversation(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    note = mem_dir / "deploy.md"
    monkeypatch.setattr(agy_recall, "INDEX_PATH", tmp_path / "index.sqlite")
    monkeypatch.setattr(agy_recall, "SHOWN_DIR", tmp_path / "shown")
    embedder = make_fake_embedder({"target": [1.0, 0.0, 0.0]})
    monkeypatch.setattr(agy_recall, "load_embedder", lambda: embedder)
    config = agy_recall.Config(
        threshold=0.5,
        top_k=3,
        min_prompt_chars=5,
        sources=[agy_recall.MemorySource(scope="local", directory=mem_dir)],
    )

    def ask(prompt: str) -> str:
        agy_recall.run_invocation_hook(
            config, {"conversationId": "conv-1", "lastUserInput": prompt}
        )
        return capsys.readouterr().out

    note.write_text("target is old")
    assert "target is old" in ask("what is the target?")
    assert ask("the target again?").strip() == "{}"

    note.write_text("target is new")
    assert "target is new" in ask("and the target now?")


def test_supersedes_replaces_bullet_updates_description_and_preserves_l2(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    setup_extractor(tmp_path, monkeypatch)
    monkeypatch.setattr(agy_recall, "INDEX_PATH", tmp_path / "index.sqlite")
    monkeypatch.setattr(agy_recall, "EPISODES_DIR", tmp_path / "memory" / "episodes")

    t1 = write_transcript(tmp_path / "s1.jsonl", 6, text="Deploy target is cluster A")
    t2 = write_transcript(tmp_path / "s2.jsonl", 6, text="Moved deploy target to cluster B")
    memory_extractor.apply_extraction(
        "s1",
        t1,
        memory_extractor.read_new_turns(t1, -1),
        {
            "episode": {
                "slug": "deploy-a",
                "title": "Initial deploy",
                "summary": "Configured cluster A",
                "bullets": ["Deploy target is cluster A"],
            },
            "topic_updates": [
                {
                    "filename": "deploy.md",
                    "name": "deploy",
                    "description": "Deploy on cluster A",
                    "section_heading": "Cluster",
                    "bullets": ["Deploy target is cluster A"],
                    "supersedes": [],
                }
            ],
            "now_live_bullets": [],
        },
    )
    memory_extractor.apply_extraction(
        "s2",
        t2,
        memory_extractor.read_new_turns(t2, -1),
        {
            "episode": {
                "slug": "deploy-b",
                "title": "Cluster migration",
                "summary": "Moved to cluster B",
                "bullets": ["Deploy target moved to cluster B"],
            },
            "topic_updates": [
                {
                    "filename": "deploy.md",
                    "name": "deploy",
                    "description": "Deploy on cluster B",
                    "section_heading": "",
                    "bullets": [],
                    "supersedes": [
                        {
                            "old_bullet": "Deploy target is cluster A",
                            "new_bullet": "Deploy target is cluster B",
                        }
                    ],
                }
            ],
            "now_live_bullets": [],
        },
    )

    topic_text = (tmp_path / "memory" / "topics" / "deploy.md").read_text()
    assert "description: Deploy on cluster B" in topic_text
    assert "cluster B" in topic_text
    assert "cluster A" not in topic_text
    assert "deploy-b.md" in topic_text
    assert "deploy-a.md" not in topic_text

    embedder = make_fake_embedder({"cluster": [1.0, 0.0, 0.0], "deploy": [1.0, 0.0, 0.0]})
    sources = [agy_recall.MemorySource(scope="local", directory=tmp_path / "memory" / "topics")]
    with agy_recall.open_index(tmp_path / "index.sqlite") as db:
        agy_recall.update_index(db, sources, lambda: embedder)
        hits = agy_recall.recall(
            db,
            embedder,
            "where is the deploy cluster?",
            scopes={"local"},
            top_k=3,
            threshold=0.5,
            exclude=set(),
        )

    assert len(hits) == 1
    assert "cluster B" in hits[0].body
    assert "cluster A" not in hits[0].body

    agy_recall.run_search_episodes("cluster A", 10)
    assert "deploy-a" in capsys.readouterr().out


def test_supersedes_protects_manual_sections_and_falls_back_on_miss(
    tmp_path: Path, monkeypatch
) -> None:
    setup_extractor(tmp_path, monkeypatch)
    topics = tmp_path / "memory" / "topics"
    topics.mkdir()
    topic_path = topics / "deploy.md"
    topic_path.write_text(
        "---\n"
        "name: deploy\n"
        "description: Old\n"
        "---\n\n"
        "## Manual notes\n"
        "- Deploy target is cluster A\n\n"
        "## Auto notes\n"
        "- [2026-12-01] Auto fact one\n"
        "- **Detail (L2):** `episodes/2026-12-01-auto.md`\n"
    )

    memory_extractor.apply_topic_update(
        {
            "filename": "deploy.md",
            "name": "deploy",
            "description": "",
            "section_heading": "Updates",
            "bullets": [],
            "supersedes": [
                {
                    "old_bullet": "Deploy target is cluster A",
                    "new_bullet": "Deploy target is cluster B",
                },
                {
                    "old_bullet": "Nonexistent bullet",
                    "new_bullet": "Fallback fact",
                },
            ],
        },
        "episodes/2027-01-01-update.md",
    )

    updated = topic_path.read_text()
    assert "- Deploy target is cluster A" in updated
    assert "Deploy target is cluster B" in updated
    assert "Fallback fact" in updated


def test_extractor_prompt_includes_relevant_topic_excerpts(tmp_path: Path, monkeypatch) -> None:
    prompts = setup_extractor(tmp_path, monkeypatch)
    topics = tmp_path / "memory" / "topics"
    topics.mkdir()
    (topics / "deploy.md").write_text(
        "---\n"
        "name: deploy\n"
        "description: Deploy notes\n"
        "---\n\n"
        "## Cluster\n"
        "- [2026-12-01] Deploy target is cluster A\n"
        "- **Detail (L2):** `episodes/2026-12-01-deploy.md`\n"
    )
    transcript = write_transcript(tmp_path / "s.jsonl", 60, text="We moved the deploy cluster target.")
    memory_extractor.save_state({"s": {"transcript_path": str(transcript), "last_step_index": -1}})

    memory_extractor.run_extraction(None, force=False, model="")

    assert len(prompts) == 1
    assert "Relevant excerpts from existing L1 topics:" in prompts[0]
    assert "Deploy target is cluster A" in prompts[0]


def test_partial_batch_failure_still_reindexes_applied_work(tmp_path: Path, monkeypatch) -> None:
    setup_extractor(tmp_path, monkeypatch)
    reindexed = []
    monkeypatch.setattr(memory_extractor, "reindex_recall", lambda: reindexed.append(True))

    transcript = write_transcript(tmp_path / "big.jsonl", 200, text="ř" * 1300)
    memory_extractor.save_state({"big": {"transcript_path": str(transcript), "last_step_index": -1}})

    original_apply = memory_extractor.apply_extraction
    calls = 0

    def fail_on_second(conv_id, tr, batch, result):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("disk hiccup")
        return original_apply(conv_id, tr, batch, result)

    monkeypatch.setattr(memory_extractor, "apply_extraction", fail_on_second)
    memory_extractor.run_extraction(None, force=False, model="")

    assert calls == 2
    assert len(reindexed) == 1
    assert memory_extractor.load_state()["big"]["last_step_index"] >= 0


def test_manual_and_legacy_bullets_stay_protected_in_mixed_section(tmp_path, monkeypatch):
    setup_extractor(tmp_path, monkeypatch)
    path = memory_extractor.TOPICS_DIR / "deploy.md"
    path.parent.mkdir()
    original = "## Notes\n- Manual\n- Legacy\n- **Detail (L2):** `episodes/old.md`\n"
    path.write_text(original)
    update = memory_extractor.apply_topic_update
    update({"filename": path.name, "bullets": ["Auto", "Sibling"]}, "episodes/a.md")
    changes = [
        {"old_bullet": old, "new_bullet": f"Updated {old}"}
        for old in ("Manual", "Legacy", "Auto")
    ]
    update({"filename": path.name, "supersedes": changes}, "episodes/b.md")
    text = path.read_text()
    assert text.startswith(original)
    for change in changes:
        line, = [line for line in text.splitlines() if change["new_bullet"] in line]
        assert "episodes/b.md" in line
    assert "episodes/a.md" in next(line for line in text.splitlines() if "Sibling" in line)


def test_repeated_facts_ignore_date_marker_and_link(tmp_path, monkeypatch):
    setup_extractor(tmp_path, monkeypatch)
    topic = {"filename": "deploy.md", "bullets": ["Deploy A", "Deploy A"]}
    memory_extractor.apply_topic_update(topic, "episodes/a.md")
    path = memory_extractor.TOPICS_DIR / "deploy.md"
    original = path.read_text()
    assert original.count("Deploy A") == 1
    topic["bullets"] = ["- [2026-01-01] Deploy A", original.splitlines()[-1]]
    memory_extractor.apply_topic_update(topic, "episodes/b.md")
    assert path.read_text() == original


def test_empty_description_does_not_consume_next_field(tmp_path, monkeypatch):
    setup_extractor(tmp_path, monkeypatch)
    path = memory_extractor.TOPICS_DIR / "deploy.md"
    path.parent.mkdir()
    original = "---\ndescription:\nname: deploy\n---\n\n# Deploy\n"
    path.write_text(original)
    assert agy_recall.split_frontmatter(original)[0] == ""
    assert memory_extractor.read_frontmatter_description(original) == ""
    memory_extractor.apply_topic_update({"filename": path.name, "description": "New"}, None)
    assert path.read_text() == original.replace("description:", "description: New")


def test_next_batch_reads_current_topics_before_reindex(tmp_path, monkeypatch):
    setup_extractor(tmp_path, monkeypatch)
    topics = memory_extractor.TOPICS_DIR
    topics.mkdir()
    path = topics / "deploy.md"
    path.write_text("- Deploy A")
    embed = make_fake_embedder({"Deploy": [1., 0., 0.]})
    monkeypatch.setattr(agy_recall, "load_embedder", lambda: embed)
    sources = [agy_recall.MemorySource(scope="local", directory=topics)]
    with agy_recall.open_index(agy_recall.INDEX_PATH) as db:
        agy_recall.update_index(db, sources, lambda: embed)
    assert memory_extractor.retrieve_excerpts_via_index("Deploy")
    path.write_text("- Deploy B")
    (topics / "new.md").write_text("- Deploy C")
    turns = memory_extractor.read_new_turns(write_transcript(tmp_path / "s", 1, "Deploy"), -1)
    excerpts = memory_extractor.retrieve_relevant_topic_excerpts(turns)
    assert "Deploy B" in excerpts and "Deploy C" in excerpts
    assert "Deploy A" not in excerpts


def test_ambiguous_correction_appends_once(tmp_path, monkeypatch, caplog):
    setup_extractor(tmp_path, monkeypatch)
    path = memory_extractor.TOPICS_DIR / "deploy.md"
    path.parent.mkdir()
    original = "- [2026-01-01] A <!-- agy:auto -->\n- [2026-02-01] A <!-- agy:auto -->\n"
    path.write_text(original)
    topic = {"filename": path.name, "supersedes": [{"old_bullet": "A", "new_bullet": "B"}]}
    for _ in range(2):
        memory_extractor.apply_topic_update(topic, "episodes/b.md")
    assert path.read_text().startswith(original)
    assert path.read_text().count("] B ") == 1
    assert "no unique automatic match" in caplog.text
