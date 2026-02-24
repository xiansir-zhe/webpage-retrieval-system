"""Structured findings scratchpad for accumulating research across index lookups."""

from datetime import datetime
from typing import Callable


class Scratchpad:
    """Accumulates findings from multiple index lookups.

    Each finding records what was learned from a specific source.
    The scratchpad can be compressed when it gets too large.
    """

    def __init__(self):
        self.findings: list[dict] = []

    def add(self, source_id: str, source_url: str, content: str) -> None:
        """Add a finding from an index lookup."""
        self.findings.append({
            "source_id": source_id,
            "source_url": source_url,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        })

    def get_latest(self, n: int = 3) -> list[dict]:
        """Get the N most recent findings."""
        return self.findings[-n:]

    def to_text(self) -> str:
        """Render all findings as readable text for context injection."""
        if not self.findings:
            return ""
        lines = []
        for i, f in enumerate(self.findings, 1):
            lines.append(f"### Finding {i} (from [{f['source_id']}] {f['source_url']})")
            lines.append(f["content"])
            lines.append("")
        return "\n".join(lines)

    def token_estimate(self) -> int:
        """Rough token count of all findings."""
        return len(self.to_text()) // 4

    def compress(self, llm_func: Callable[[str], str]) -> None:
        """Replace all findings with a single compressed summary."""
        if len(self.findings) <= 1:
            return
        text = self.to_text()
        compressed = llm_func(
            f"Compress these research findings into a concise summary preserving all key facts and code examples:\n\n{text}\n\nCompressed:"
        )
        self.findings = [{
            "source_id": "compressed",
            "source_url": "",
            "content": compressed,
            "timestamp": datetime.now().isoformat(),
        }]

    def clear(self) -> None:
        """Clear all findings."""
        self.findings = []

    def __len__(self) -> int:
        return len(self.findings)

    def __bool__(self) -> bool:
        return len(self.findings) > 0
