"""Three-tier memory manager with disk-backed summary cache."""

import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Callable


class MemoryManager:
    """Manages Tier 1 summary cache on disk.

    Tier 0: Index descriptions (managed by registry, always in prompt)
    Tier 1: Compressed summaries (this class — cached on disk)
    Tier 2: Full page content (ephemeral, managed by agent)
    """

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir / "summaries"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, index_id: str) -> Path:
        return self.cache_dir / f"{index_id}.json"

    def load_summary(self, index_id: str) -> dict | None:
        """Load cached summary entry. Returns dict with keys: index_id, source_url, summary, fetched_at, token_estimate."""
        path = self._cache_path(index_id)
        if path.exists():
            return json.loads(path.read_text())
        return None

    def save_summary(self, index_id: str, source_url: str, summary: str) -> None:
        """Save a compressed summary to disk cache."""
        entry = {
            "index_id": index_id,
            "source_url": source_url,
            "summary": summary,
            "fetched_at": datetime.now().isoformat(),
            "token_estimate": len(summary) // 4,
        }
        self._cache_path(index_id).write_text(
            json.dumps(entry, indent=2, ensure_ascii=False)
        )

    def is_fresh(self, index_id: str, ttl_days: int = 30) -> bool:
        """Check if cached summary is within TTL."""
        entry = self.load_summary(index_id)
        if not entry:
            return False
        fetched = datetime.fromisoformat(entry["fetched_at"])
        return datetime.now() - fetched < timedelta(days=ttl_days)

    def get_or_fetch(self, index_id: str, ttl_days: int,
                     fetch_func: Callable[[], str], source_url: str) -> str:
        """Return cached summary if fresh, otherwise call fetch_func and cache result."""
        if self.is_fresh(index_id, ttl_days):
            entry = self.load_summary(index_id)
            return entry["summary"]
        summary = fetch_func()
        self.save_summary(index_id, source_url, summary)
        return summary

    def clear(self, index_id: str | None = None) -> int:
        """Clear one or all cached summaries. Returns count of cleared entries."""
        if index_id:
            path = self._cache_path(index_id)
            if path.exists():
                path.unlink()
                return 1
            return 0
        count = 0
        for path in self.cache_dir.glob("*.json"):
            path.unlink()
            count += 1
        return count

    def list_cached(self) -> list[dict]:
        """List all cached summaries with metadata."""
        results = []
        for path in sorted(self.cache_dir.glob("*.json")):
            entry = json.loads(path.read_text())
            results.append(entry)
        return results
