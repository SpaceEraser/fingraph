from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

import yaml  # pyright: ignore[reportMissingTypeStubs]


@dataclass(frozen=True)
class Taxonomy:
    categories: Dict[str, List[str]]

    @property
    def category_set(self) -> Set[str]:
        return set(self.categories.keys())

    @property
    def subcategory_set(self) -> Set[Tuple[str, str]]:
        pairs: Set[Tuple[str, str]] = set()
        for cat, subs in self.categories.items():
            for sub in subs:
                pairs.add((cat, sub))
        return pairs

    def is_valid(self, category: str, subcategory: str | None) -> bool:
        if not category:
            return False
        if category not in self.categories:
            return False
        if subcategory is None:
            return True
        return subcategory in set(self.categories.get(category, []))


def load_taxonomy(path: Path) -> Taxonomy:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cats = data.get("categories", {}) or {}
    # Normalize to strings
    norm: Dict[str, List[str]] = {}
    for cat, subs in cats.items():
        c = str(cat).strip()
        norm[c] = [str(s).strip() for s in (subs or [])]
    return Taxonomy(categories=norm)
