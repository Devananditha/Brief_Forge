"""Phase 2 offline tests for VirtualWorkspace and token-threshold summarization guard."""

from __future__ import annotations

import pytest

from briefforge.agent.workspace import (
    MAX_FILE_BYTES,
    TRUNCATION_SUFFIX,
    VirtualWorkspace,
    compact_worker_messages,
    estimate_tokens,
)


def test_workspace_rejects_invalid_and_traversal_paths() -> None:
    ws = VirtualWorkspace()
    invalid_paths = [
        "/etc/passwd",
        "workspace/news.md",
        "/workspace/",
        "/workspace/../secrets.md",
        "/workspace/sub\\file.md",
        "/workspace/foo//bar.md",
    ]
    for bad_path in invalid_paths:
        with pytest.raises(ValueError):
            ws.write_file(bad_path, "hello")
        with pytest.raises(ValueError):
            ws.read_file(bad_path)


def test_workspace_enforces_16kb_utf8_truncation() -> None:
    ws = VirtualWorkspace()
    # Multi-byte UTF-8 characters to verify clean boundary slicing
    oversized = "é" * 20_000
    stored = ws.write_file("/workspace/news_signals.md", oversized, author="news_financials")

    assert stored.endswith(TRUNCATION_SUFFIX)
    assert len(stored.encode("utf-8")) <= MAX_FILE_BYTES
    assert ws.read_file("/workspace/news_signals.md") == stored


def test_workspace_bundle_for_synthesis_orders_files_alphabetically() -> None:
    ws = VirtualWorkspace()
    ws.write_file("/workspace/product_stack.md", "Stack details [SRC-02]", author="product_stack")
    ws.write_file("/workspace/news_signals.md", "Funding news [SRC-01]", author="news_financials")
    ws.write_file("/workspace/pain_points.md", "Hiring bottleneck [SRC-03]", author="pain_points")

    assert ws.list_files() == [
        "/workspace/news_signals.md",
        "/workspace/pain_points.md",
        "/workspace/product_stack.md",
    ]

    bundle = ws.bundle_for_synthesis()
    idx_news = bundle.index("=== FILE: /workspace/news_signals.md (author: news_financials) ===")
    idx_pain = bundle.index("=== FILE: /workspace/pain_points.md (author: pain_points) ===")
    idx_prod = bundle.index("=== FILE: /workspace/product_stack.md (author: product_stack) ===")
    assert idx_news < idx_pain < idx_prod


def test_compact_worker_messages_shrinks_history_and_preserves_src_tags() -> None:
    system_msg = {"role": "system", "content": "You are an isolated worker."}
    mid_1 = {
        "role": "user",
        "content": "OBSERVATIONS [SRC-01] " + ("A" * 12_000),
    }
    mid_2 = {
        "role": "assistant",
        "content": "Intermediate note referencing [SRC-07] " + ("B" * 12_000),
    }
    mid_3 = {
        "role": "user",
        "content": "More observations [SRC-12] " + ("C" * 8_000),
    }
    latest_assistant = {"role": "assistant", "content": "Latest step [SRC-14]"}
    latest_user = {"role": "user", "content": "Finalize distilled_markdown."}

    messages = [system_msg, mid_1, mid_2, mid_3, latest_assistant, latest_user]
    assert estimate_tokens(messages) > 6000

    compacted = compact_worker_messages(messages, max_tokens=6000)

    assert len(compacted) == 4
    assert compacted[0] == system_msg
    assert compacted[-2:] == [latest_assistant, latest_user]
    assert estimate_tokens(compacted) < 6000

    compressed_text = compacted[1]["content"]
    assert "[SRC-01]" in compressed_text
    assert "[SRC-07]" in compressed_text
    assert "[SRC-12]" in compressed_text
