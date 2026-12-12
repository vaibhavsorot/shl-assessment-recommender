"""Loads the scraped SHL catalog and exposes it in a shape the agent can use.

The catalog file is the source of truth: every name/URL we ever return comes from here.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import config

# SHL's published test-type legend.
TYPE_CODES = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}
CODE_NAMES = {v: k for k, v in TYPE_CODES.items()}

# Short names people use in conversation -> catalog names. Kept small and explicit.
MANUAL_ALIASES = {
    "opq": "Occupational Personality Questionnaire OPQ32r",
    "opq32": "Occupational Personality Questionnaire OPQ32r",
    "opq32r": "Occupational Personality Questionnaire OPQ32r",
    "gsa": "Global Skills Assessment",
    "mq": "Motivation Questionnaire MQM5",
    "mqm5": "Motivation Questionnaire MQM5",
    "g+": "SHL Verify Interactive G+",
    "verify g+": "SHL Verify Interactive G+",
}


ABBREVIATIONS = {"Manufac.": "Manufacturing", "Indust.": "Industrial", "Serv-": "Service ", "Admin ": "Administration "}


def fix_mojibake(text: str) -> str:
    """Repairs UTF-8 text that was decoded as cp1252 (e.g. 'â€“' -> '–')."""
    if not text or not any(marker in text for marker in ("â", "Ã", "Â")):
        return text
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def normalize(text: str) -> str:
    text = fix_mojibake(text).lower()
    text = text.replace("–", "-").replace("—", "-").replace("[", "(").replace("]", ")")
    return re.sub(r"\s+", " ", text).strip()


def parse_minutes(duration: str) -> int | None:
    match = re.search(r"(\d+)", duration or "")
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class Assessment:
    id: str
    name: str            # exact catalog name, returned to the client unchanged
    url: str
    description: str
    keys: tuple[str, ...]
    job_levels: tuple[str, ...]
    languages: tuple[str, ...]
    duration_minutes: int | None
    remote: bool
    adaptive: bool
    display_name: str = field(compare=False, default="")

    @property
    def type_codes(self) -> list[str]:
        return [TYPE_CODES[k] for k in self.keys if k in TYPE_CODES]

    @property
    def test_type(self) -> str:
        return ", ".join(self.type_codes)  # contract format, e.g. "C, K"

    def search_text(self) -> str:
        name = self.display_name
        for short, full in ABBREVIATIONS.items():
            name = name.replace(short, full)
        return " ".join([
            name, name,  # name weighted twice
            " ".join(self.keys), " ".join(self.job_levels), self.description,
        ])


    def compact(self, desc_chars: int = 220) -> str:
        """One line used inside prompts."""
        duration = f"{self.duration_minutes} min" if self.duration_minutes else "n/a"
        levels = ", ".join(self.job_levels[:4]) or "n/a"
        desc = self.description[:desc_chars].rsplit(" ", 1)[0] if len(self.description) > desc_chars else self.description
        return (f"[{self.id}] {self.display_name} | type={self.test_type} | {duration} | "
                f"remote={'yes' if self.remote else 'no'} adaptive={'yes' if self.adaptive else 'no'} | "
                f"levels: {levels} | {desc}")

    def full_record(self) -> dict:
        return {
            "name": self.display_name,
            "url": self.url,
            "test_types": [f"{c} ({CODE_NAMES[c]})" for c in self.type_codes],
            "duration_minutes": self.duration_minutes,
            "remote_testing": self.remote,
            "adaptive": self.adaptive,
            "job_levels": list(self.job_levels),
            "languages": list(self.languages),
            "description": self.description,
        }


class Catalog:
    def __init__(self, items: list[Assessment]):
        if not items:
            raise ValueError("catalog is empty")
        self.items = items
        self.by_id = {a.id: a for a in items}
        self.by_url = {a.url.rstrip("/"): a for a in items}
        self.by_norm_name = {normalize(a.display_name): a for a in items}
        self.aliases = {k: self.by_norm_name[normalize(v)] for k, v in MANUAL_ALIASES.items()
                        if normalize(v) in self.by_norm_name}

    def __len__(self) -> int:
        return len(self.items)

    def get_by_url(self, url: str) -> Assessment | None:
        return self.by_url.get(url.strip().rstrip("/").rstrip(".,);]"))

    def find_by_name(self, name: str) -> Assessment | None:
        """Exact or alias lookup; used to ground names the LLM or user mentions."""
        key = normalize(name).strip(" .,'\"*")
        if not key:
            return None
        if key in self.by_norm_name:
            return self.by_norm_name[key]
        if key in self.aliases:
            return self.aliases[key]
        # Unique containment, e.g. "OPQ32r" -> "Occupational Personality Questionnaire OPQ32r".
        hits = [a for n, a in self.by_norm_name.items() if key in n] if len(key) >= 4 else []
        if len(hits) == 1:
            return hits[0]
        return None

    def name_index(self) -> str:
        """All names, one per line, for prompts that must map free text to exact names."""
        return "\n".join(f"{a.display_name} [{a.test_type}]" for a in self.items)


def _load_raw(path: Path) -> list[dict]:
    # The scraped file contains raw control characters inside strings, so parse leniently.
    return json.loads(path.read_text(encoding="utf-8"), strict=False)


@lru_cache(maxsize=1)
def load_catalog(path: str | None = None) -> Catalog:
    raw = _load_raw(Path(path) if path else config.CATALOG_PATH)
    items: list[Assessment] = []
    seen_urls: set[str] = set()
    for row in raw:
        url = (row.get("link") or "").strip()
        name = (row.get("name") or "").strip()
        if not url or not name or url in seen_urls or row.get("status", "ok") != "ok":
            continue
        seen_urls.add(url)
        items.append(Assessment(
            id=str(row.get("entity_id") or len(items)),
            name=name,
            url=url,
            description=re.sub(r"\s+", " ", fix_mojibake(row.get("description") or "")).strip(),
            keys=tuple(row.get("keys") or ()),
            job_levels=tuple(row.get("job_levels") or ()),
            languages=tuple(row.get("languages") or ()),
            duration_minutes=parse_minutes(row.get("duration") or row.get("duration_raw") or ""),
            remote=(row.get("remote") == "yes"),
            adaptive=(row.get("adaptive") == "yes"),
            display_name=re.sub(r"\s+", " ", fix_mojibake(name)).strip(),
        ))
    return Catalog(items)
