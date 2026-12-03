"""Virtual file-system workspace and token-threshold summarization guard (Invariants I-2, I-3)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_FILE_BYTES = 16_384
TRUNCATION_SUFFIX = "\n...[TRUNCATED]"
_WORKSPACE_PREFIX = "/workspace/"
_SRC_TAG_RE = re.compile(r"\[SRC-\d{2,}\]")


def validate_workspace_path(path: str) -> str:
    """Validate that a virtual workspace path is strictly under `/workspace/` without traversal."""
    if not isinstance(path, str) or not path.startswith(_WORKSPACE_PREFIX):
        raise ValueError(f"Invalid workspace path {path!r}: must start with '{_WORKSPACE_PREFIX}'.")
    if "\\" in path or ".." in path or "\x00" in path:
        raise ValueError(f"Invalid workspace path {path!r}: illegal traversal or separator.")
    rel = path[len(_WORKSPACE_PREFIX) :]
    if not rel or rel.strip() != rel or any(part in ("", ".", "..") for part in rel.split("/")):
        raise ValueError(f"Invalid workspace path {path!r}: malformed relative file path.")
    return path


def _truncate_utf8(content: str, max_bytes: int = MAX_FILE_BYTES) -> str:
    """Truncate text cleanly at UTF-8 character boundaries within `max_bytes`."""
    encoded = content.encode("utf-8")
    if len(encoded) <= max_bytes:
        return content
    suffix_bytes = TRUNCATION_SUFFIX.encode("utf-8")
    budget = max(0, max_bytes - len(suffix_bytes))
    truncated_text = encoded[:budget].decode("utf-8", errors="ignore")
    return f"{truncated_text}{TRUNCATION_SUFFIX}"


def estimate_tokens(payload: str | list[dict[str, str]]) -> int:
    """Fast deterministic token estimate (~4 chars per token)."""
    if isinstance(payload, str):
        return max(1, len(payload) // 4)
    return sum(max(1, len(msg.get("content", "")) // 4) for msg in payload)


def compact_worker_messages(
    messages: list[dict[str, str]],
    max_tokens: int = 6000,
) -> list[dict[str, str]]:
    """Compress intermediate worker observations if total tokens exceed `max_tokens`.

    Always preserves `messages[0]` (system prompt), the latest 2 messages, and every
    `[SRC-XX]` citation tag from compressed intermediate messages.
    """
    if len(messages) <= 3 or estimate_tokens(messages) <= max_tokens:
        return list(messages)

    system_msg = messages[0]
    tail_msgs = messages[-2:]
    middle_msgs = messages[1:-2]

    seen_tags: list[str] = []
    seen_set: set[str] = set()
    digest_lines: list[str] = []

    for msg in middle_msgs:
        content = msg.get("content", "")
        for tag in _SRC_TAG_RE.findall(content):
            if tag not in seen_set:
                seen_set.add(tag)
                seen_tags.append(tag)
        first_line = " ".join(content.strip().splitlines()[:2])[:180]
        if first_line:
            role = msg.get("role", "user").upper()
            digest_lines.append(f"- [{role}] {first_line}")

    preserved_header = (
        f"Preserved source IDs: {', '.join(seen_tags)}"
        if seen_tags
        else "Preserved source IDs: none"
    )

    head_tail_tokens = estimate_tokens([system_msg, *tail_msgs])
    remaining_token_budget = max(120, max_tokens - head_tail_tokens - 20)
    max_summary_chars = remaining_token_budget * 4

    summary_body = "\n".join(digest_lines)
    summary_text = (
        f"[COMPRESSED WORKER OBSERVATIONS]\n{preserved_header}\n{summary_body}"
    ).strip()

    if len(summary_text) > max_summary_chars:
        prefix = f"[COMPRESSED WORKER OBSERVATIONS]\n{preserved_header}\n"
        body_budget = max(0, max_summary_chars - len(prefix) - 16)
        trimmed_body = summary_body[:body_budget].rstrip()
        summary_text = f"{prefix}{trimmed_body}\n...[COMPACTED]" if trimmed_body else prefix.strip()

    return [
        system_msg,
        {"role": "user", "content": summary_text},
        *tail_msgs,
    ]


@dataclass(slots=True)
class WorkspaceFile:
    """Single virtual Markdown note inside VirtualWorkspace."""

    path: str
    content: str
    author: str
    token_estimate: int


@dataclass
class VirtualWorkspace:
    """In-memory virtual `/workspace/*.md` store with strict path and size bounds."""

    max_file_bytes: int = MAX_FILE_BYTES
    _files: dict[str, WorkspaceFile] = field(default_factory=dict)

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Fast deterministic token estimate for a text string."""
        return estimate_tokens(text)

    def write_file(self, path: str, content: str, author: str = "worker") -> str:
        """Validate path, enforce 16 KB UTF-8 cap, and store a workspace note."""
        valid_path = validate_workspace_path(path)
        bounded = _truncate_utf8(content, max_bytes=self.max_file_bytes)
        self._files[valid_path] = WorkspaceFile(
            path=valid_path,
            content=bounded,
            author=author,
            token_estimate=estimate_tokens(bounded),
        )
        return bounded

    def read_file(self, path: str) -> str:
        """Read a file from the virtual workspace or raise FileNotFoundError."""
        valid_path = validate_workspace_path(path)
        if valid_path not in self._files:
            raise FileNotFoundError(f"Workspace file not found: {valid_path}")
        return self._files[valid_path].content

    def list_files(self) -> list[str]:
        """Return sorted virtual file paths."""
        return sorted(self._files.keys())

    def get_files_dict(self) -> dict[str, str]:
        """Return a sorted mapping of virtual path to Markdown content."""
        return {path: self._files[path].content for path in self.list_files()}

    def list_records(self) -> list[WorkspaceFile]:
        """Return all WorkspaceFile records sorted by virtual path."""
        return [self._files[path] for path in self.list_files()]

    def bundle_for_synthesis(self) -> str:
        """Concatenate all workspace files with explicit file and author headers."""
        sections: list[str] = []
        for path in self.list_files():
            wf = self._files[path]
            sections.append(f"=== FILE: {wf.path} (author: {wf.author}) ===\n{wf.content}")
        return "\n\n".join(sections)
