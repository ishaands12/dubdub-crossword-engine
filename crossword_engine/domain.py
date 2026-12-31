"""Shared data contracts for generation, play, and policy updates."""

from dataclasses import dataclass
from typing import Literal

Topic = Literal["sports", "entertainment", "current_affairs", "other"]
Evidence = Literal["headline", "body"]
Access = Literal["full", "headline"]
Outcome = Literal["correct", "wrong", "blank"]
Direction = Literal["across", "down"]

TOPICS = frozenset(("sports", "entertainment", "current_affairs", "other"))


@dataclass(frozen=True)
class Term:
    answer: str
    clue: str
    evidence: Evidence


@dataclass(frozen=True)
class Article:
    title: str
    url: str
    published_date: str
    topic: Topic
    body: str
    terms: tuple[Term, ...]


@dataclass(frozen=True)
class Candidate:
    answer: str
    clue: str
    evidence: Evidence
    article: Article


@dataclass(frozen=True)
class Entry:
    id: str
    direction: Direction
    row: int
    col: int
    candidate: Candidate


@dataclass(frozen=True)
class Puzzle:
    puzzle_id: str
    news_date: str
    grid: tuple[str, ...]
    entries: tuple[Entry, ...]


@dataclass(frozen=True)
class Persona:
    id: str
    topics: frozenset[Topic]
    miss_limit: int


PERSONAS = (
    Persona("sports_fan", frozenset({"sports"}), 3),
    Persona("entertainment_fan", frozenset({"entertainment"}), 4),
    Persona("current_affairs_fan", frozenset({"current_affairs"}), 6),
)


@dataclass(frozen=True)
class Attempt:
    word: str
    guess: str
    outcome: Outcome
    pattern_before: str
    access: Access
    evidence: Evidence
    topic: Topic
    miss_streak_before: int
    miss_streak_after: int


@dataclass(frozen=True)
class Play:
    persona: str
    attempts: tuple[Attempt, ...]
    unattempted: tuple[str, ...]
    gave_up: bool
    words_solved: int


def entry_cells(entry: Entry) -> tuple[tuple[int, int], ...]:
    """Translate 1-based crossword coordinates to 0-based grid indices."""
    row_step = int(entry.direction == "down")
    col_step = int(entry.direction == "across")
    return tuple(
        (entry.row - 1 + offset * row_step, entry.col - 1 + offset * col_step)
        for offset in range(len(entry.candidate.answer))
    )
