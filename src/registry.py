"""Index registry — manages the collection of known web page indexes."""

from __future__ import annotations

import json
from pathlib import Path

from rank_bm25 import BM25Okapi

from .models import IndexEntry


class IndexRegistry:
    def __init__(self, registry_path: Path) -> None:
        """Load or create the registry JSON file."""
        self.registry_path = registry_path
        self.entries: dict[str, IndexEntry] = {}
        self._load()

    def _load(self) -> None:
        """Load entries from JSON file. Create empty if not exists."""
        if self.registry_path.exists():
            data = json.loads(self.registry_path.read_text())
            for item in data:
                entry = IndexEntry(**item)
                self.entries[entry.id] = entry
        else:
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            self._save()

    def _save(self) -> None:
        """Persist entries to JSON."""
        data = [entry.model_dump(mode="json") for entry in self.entries.values()]
        self.registry_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    def add(self, entry: IndexEntry) -> None:
        """Add or update an index entry."""
        self.entries[entry.id] = entry
        self._save()

    def remove(self, index_id: str, cascade: bool = True) -> list[str]:
        """Remove an index entry.

        Args:
            index_id: The entry to remove.
            cascade: If True, also remove all descendants.
                     If False, reparent children to the removed entry's parent.

        Returns:
            List of removed entry IDs (empty if not found).
        """
        if index_id not in self.entries:
            return []

        removed_ids: list[str] = []
        if cascade:
            # Collect all descendant IDs via BFS
            queue = [index_id]
            while queue:
                current = queue.pop(0)
                if current in self.entries:
                    removed_ids.append(current)
                    queue.extend(e.id for e in self.get_children(current))
            for rid in removed_ids:
                del self.entries[rid]
        else:
            # Reparent children to the removed entry's parent
            parent_id = self.entries[index_id].parent_id
            for child in self.get_children(index_id):
                child_updated = child.model_copy(update={"parent_id": parent_id})
                self.entries[child.id] = child_updated
            removed_ids.append(index_id)
            del self.entries[index_id]

        self._save()
        return removed_ids

    def get(self, index_id: str) -> IndexEntry | None:
        return self.entries.get(index_id)

    def list_all(self) -> list[IndexEntry]:
        return list(self.entries.values())

    def search_by_tags(self, tags: list[str]) -> list[IndexEntry]:
        """Return entries matching ANY of the given tags."""
        tag_set = set(t.lower() for t in tags)
        return [
            e
            for e in self.entries.values()
            if tag_set & set(t.lower() for t in e.tags)
        ]

    def search_by_query(self, query: str, top_k: int = 5) -> list[IndexEntry]:
        """BM25 search over index descriptions + tags.

        Falls back to keyword matching when there are too few entries
        for BM25 to produce meaningful scores.
        """
        if not self.entries:
            return []
        entries = list(self.entries.values())
        query_terms = set(query.lower().split())

        # For very few entries, BM25 IDF is unreliable — use keyword overlap
        if len(entries) <= 3:
            scored = []
            for e in entries:
                text = f"{e.description} {' '.join(e.tags)}".lower()
                score = sum(1 for t in query_terms if t in text)
                if score > 0:
                    scored.append((e, score))
            scored.sort(key=lambda x: x[1], reverse=True)
            return [e for e, _ in scored[:top_k]]

        corpus = [f"{e.description} {' '.join(e.tags)}" for e in entries]
        tokenized = [doc.lower().split() for doc in corpus]
        bm25 = BM25Okapi(tokenized)
        scores = bm25.get_scores(query.lower().split())
        ranked = sorted(zip(entries, scores), key=lambda x: x[1], reverse=True)
        return [entry for entry, score in ranked[:top_k] if score > 0]

    def get_children(self, parent_id: str) -> list[IndexEntry]:
        """Get child indexes for hierarchical navigation."""
        return [e for e in self.entries.values() if e.parent_id == parent_id]

    def get_roots(self) -> list[IndexEntry]:
        """Get top-level indexes (no parent)."""
        return [e for e in self.entries.values() if e.parent_id is None]

    def get_parent(self, index_id: str) -> IndexEntry | None:
        """Look up the parent entry of a given index."""
        entry = self.entries.get(index_id)
        if entry and entry.parent_id:
            return self.entries.get(entry.parent_id)
        return None

    def get_path(self, index_id: str) -> list[IndexEntry]:
        """Walk up the parent chain, return [root, ..., entry].

        Includes a cycle guard to prevent infinite loops.
        """
        entry = self.entries.get(index_id)
        if not entry:
            return []
        path = [entry]
        visited: set[str] = {entry.id}
        current = entry
        while current.parent_id:
            if current.parent_id in visited:
                break  # cycle detected
            parent = self.entries.get(current.parent_id)
            if not parent:
                break  # orphan — parent was deleted
            visited.add(parent.id)
            path.append(parent)
            current = parent
        path.reverse()
        return path

    def get_tree(self, root_id: str | None = None, indent: int = 0) -> str:
        """Recursive DFS producing indented plain-text tree.

        If root_id is None, renders the full forest from all roots.
        """
        lines: list[str] = []
        if root_id is None:
            roots = self.get_roots()
            for root in sorted(roots, key=lambda e: e.id):
                lines.append(self.get_tree(root.id, indent))
            # Also show orphans
            orphans = self.get_orphans()
            if orphans:
                lines.append("  " * indent + "(orphaned entries)")
                for o in sorted(orphans, key=lambda e: e.id):
                    lines.append(self.get_tree(o.id, indent + 1))
            return "\n".join(lines) if lines else "(empty)"
        entry = self.entries.get(root_id)
        if not entry:
            return ""
        prefix = "  " * indent
        child_count = len(self.get_children(root_id))
        suffix = f" [{child_count} children]" if child_count else ""
        lines.append(f"{prefix}- {entry.id}{suffix}")
        children = self.get_children(root_id)
        for child in sorted(children, key=lambda e: e.id):
            lines.append(self.get_tree(child.id, indent + 1))
        return "\n".join(lines)

    def move(self, index_id: str, new_parent_id: str | None) -> bool:
        """Reparent an entry. Returns False if it would create a cycle or entry not found.

        Pass new_parent_id=None to make it a root entry.
        """
        entry = self.entries.get(index_id)
        if not entry:
            return False
        if new_parent_id is not None:
            if new_parent_id not in self.entries:
                return False
            # Cycle detection: walk up from new_parent to ensure we don't hit index_id
            visited: set[str] = {index_id}
            current = self.entries.get(new_parent_id)
            while current:
                if current.id in visited:
                    return False  # would create cycle
                visited.add(current.id)
                current = self.entries.get(current.parent_id) if current.parent_id else None
        updated = entry.model_copy(update={"parent_id": new_parent_id})
        self.entries[index_id] = updated
        self._save()
        return True

    def get_orphans(self) -> list[IndexEntry]:
        """Find entries whose parent_id references a non-existent entry."""
        return [
            e for e in self.entries.values()
            if e.parent_id is not None and e.parent_id not in self.entries
        ]

    def format_for_prompt(self, entries: list[IndexEntry] | None = None) -> str:
        """Format index entries as text for injection into LLM system prompt.

        When entries is None (default), shows tree view of all entries.
        When explicit entries list is given, shows flat format.
        """
        if entries is not None:
            # Flat format for explicit entry lists (e.g. search results)
            if not entries:
                return "(No matching indexes)"
            lines = []
            for e in entries:
                tags_str = ", ".join(e.tags) if e.tags else "none"
                cached = "cached" if e.last_fetched else "not fetched"
                lines.append(
                    f"- [{e.id}] ({cached}) tags:[{tags_str}]\n  {e.description}"
                )
            return "\n".join(lines)

        # Tree view for all entries
        all_entries = self.list_all()
        if not all_entries:
            return "(No indexes registered yet)"
        return self.get_tree()

    def update(self, index_id: str, **kwargs) -> IndexEntry | None:
        """Update fields on an existing entry."""
        entry = self.entries.get(index_id)
        if not entry:
            return None
        updated = entry.model_copy(update=kwargs)
        self.entries[index_id] = updated
        self._save()
        return updated
