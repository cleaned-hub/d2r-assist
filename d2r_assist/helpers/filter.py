"""Filtering utilities for overlay items."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from rapidfuzz import fuzz, process

Detection = Tuple[Sequence[Sequence[float]], str, float]


class ItemRarity(Enum):
    BASE = "base"
    MAGIC = "magic"
    UNIQUE = "unique"
    SET = "set"
    RUNE = "rune"

    @classmethod
    def from_label(cls, label: str | None) -> Optional["ItemRarity"]:
        if not label:
            return None
        text = label.strip().lower()
        mapping = {
            "base": cls.BASE,
            "white": cls.BASE,
            "grey": cls.BASE,
            "gray": cls.BASE,
            "magic": cls.MAGIC,
            "blue": cls.MAGIC,
            "unique": cls.UNIQUE,
            "yellow": cls.UNIQUE,
            "orange": cls.RUNE,
            "rune": cls.RUNE,
            "set": cls.SET,
            "green": cls.SET,
        }
        return mapping.get(text)

class OverlayItem:
    def __init__(self, term: str, normalized: str, rarity: Optional[ItemRarity]) -> None:
        self.term = term
        self.normalized = normalized
        self.rarity = rarity


class MatchedDetection:
    def __init__(
        self,
        bbox: Sequence[Sequence[float]],
        text: str,
        confidence: float,
        matches: Tuple[OverlayItem, ...],
    ) -> None:
        self.bbox = bbox
        self.text = text
        self.confidence = confidence
        self.matches = matches

def load_filter_terms(path: str | None) -> List[OverlayItem]:
    """Load overlay filter entries (term[:rarity]) from the given file."""
    if path is None:
        return []
    filter_path = Path(path)
    if not filter_path.exists():
        return []
    entries: List[OverlayItem] = []
    for raw_line in filter_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split(":", 1)]
        term = parts[0]
        if not term:
            continue
        normalized = " ".join(term.lower().split())
        if not normalized:
            continue
        rarity = ItemRarity.from_label(parts[1]) if len(parts) > 1 else None
        entries.append(OverlayItem(term=term, normalized=normalized, rarity=rarity))
    return entries


def build_filter_index(filters: Iterable[str]) -> Dict[str, List[str]]:
    """Build a rough index keyed by first character of each word."""
    index: Dict[str, Set[str]] = {}
    for term in filters:
        if not term:
            continue
        keys = set()
        keys.add(term[0])
        for token in term.split():
            if token:
                keys.add(token[0])
        for key in keys:
            index.setdefault(key, set()).add(term)
    return {key: list(values) for key, values in index.items()}


def match_overlay_items(
    detections: Iterable[Detection],
    filters: List[OverlayItem],
    index: Dict[str, List[str]] | None = None,
    cutoff: float = 0.6,
) -> List[MatchedDetection]:
    """Return detections whose text fuzzy matches any filter term."""
    detection_list = list(detections)
    if not detection_list:
        return []
    if not filters:
        return [MatchedDetection(bbox, text, conf, ()) for bbox, text, conf in detection_list]

    normalized_terms = tuple(item.normalized for item in filters)
    cutoff_score = cutoff * 100 if cutoff <= 1 else cutoff
    cutoff_score = max(0.0, min(100.0, cutoff_score))
    score_cutoff = int(round(cutoff_score))

    term_map: Dict[str, Tuple[OverlayItem, ...]] = {}
    for item in filters:
        term_map.setdefault(item.normalized, []).append(item)
    term_map = {key: tuple(values) for key, values in term_map.items()}

    candidate_cache: Dict[frozenset[str], Tuple[str, ...]] = {}
    cache: Dict[str, Tuple[OverlayItem, ...] | None] = {}

    matched: List[MatchedDetection] = []

    def _record_match(term_key: str, normalized: str, bbox, text, conf) -> None:
        entries = term_map.get(term_key)
        if not entries:
            cache[normalized] = None
            return
        cache[normalized] = entries
        matched.append(MatchedDetection(bbox, text, conf, entries))

    for bbox, text, conf in detection_list:
        normalized = " ".join(text.lower().split())
        if not normalized:
            continue

        if normalized in cache:
            cached = cache[normalized]
            if cached:
                matched.append(MatchedDetection(bbox, text, conf, cached))
            continue

        candidates_set: Set[str] = set()
        if index:
            tokens = normalized.split()
            potential_keys = {normalized[0]} if normalized else set()
            potential_keys.update(token[0] for token in tokens if token)
            for key in potential_keys:
                candidates_set.update(index.get(key, []))

        if candidates_set:
            key = frozenset(candidates_set)
            candidate_terms = candidate_cache.get(key)
            if candidate_terms is None:
                candidate_terms = tuple(candidates_set)
                candidate_cache[key] = candidate_terms
        else:
            candidate_terms = normalized_terms

        found = False
        for term in candidate_terms:
            if term in normalized:
                _record_match(term, normalized, bbox, text, conf)
                found = True
                break
        if found:
            continue

        result = process.extractOne(
            normalized,
            candidate_terms,
            scorer=fuzz.ratio,
            processor=None,
            score_cutoff=score_cutoff,
        )
        if result is not None:
            _record_match(result[0], normalized, bbox, text, conf)
        else:
            cache[normalized] = None

    return matched
