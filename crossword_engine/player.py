"""Play with public clues and news while the runner owns solution verification."""

from collections.abc import Callable
from dataclasses import dataclass
import re

from .domain import Article, Attempt, Entry, Persona, Play, Puzzle, entry_cells


@dataclass(frozen=True)
class ClueView:
    word: str
    clue: str
    pattern: str


@dataclass(frozen=True)
class ArticleView:
    title: str
    body: str | None


Guesser = Callable[[ClueView, tuple[ArticleView, ...]], str]

_WORDS = re.compile(r"(?<![A-Za-z])[A-Za-z]+(?![A-Za-z])")
_SENTENCES = re.compile(r"[.!?\n]+")
_COMMON = frozenset(
    "A AN AND ARE AS AT BE BY FOR FROM HAD HAS HAVE IN IS IT ITS OF ON OR "
    "THAT THE THEIR THIS TO WAS WERE WHAT WHEN WHERE WHICH WHO WILL WITH".split()
)


def _tokens(text: str) -> list[str]:
    return [match.group().upper() for match in _WORDS.finditer(text)]


def default_guesser(clue: ClueView, articles: tuple[ArticleView, ...]) -> str:
    """Match clue words with nearby news words that fit the visible squares.

    This deterministic baseline can use direct lexical evidence and crossings.
    Clues phrased as synonyms or requiring background knowledge can stump it.
    """
    if "?" not in clue.pattern:
        return clue.pattern
    anchor_terms = set(_tokens(clue.clue)) - _COMMON
    fits = re.compile(clue.pattern.replace("?", "[A-Z]")).fullmatch
    best_scores: dict[str, tuple[int, int]] = {}
    for article in articles:
        passages = [article.title]
        if article.body is not None:
            passages.extend(_SENTENCES.split(article.body))
        for passage in passages:
            words = _tokens(passage)
            anchor_positions = [i for i, word in enumerate(words) if word in anchor_terms]
            overlap = len(set(words) & anchor_terms)
            if not overlap:
                continue
            for index, word in enumerate(words):
                if word in anchor_terms or word in _COMMON or not fits(word):
                    continue
                proximity = min(abs(index - anchor) for anchor in anchor_positions)
                score = (overlap, -proximity)
                if word not in best_scores or score > best_scores[word]:
                    best_scores[word] = score

    if not best_scores:
        return ""
    top_score = max(best_scores.values())
    best_words = [word for word, score in best_scores.items() if score == top_score]
    return best_words[0] if len(best_words) == 1 else ""


def _pattern(entry: Entry, letters: dict[tuple[int, int], str]) -> str:
    return "".join(letters.get(cell, "?") for cell in entry_cells(entry))


def play(
    puzzle: Puzzle,
    articles: tuple[Article, ...],
    persona: Persona,
    *,
    guesser: Guesser = default_guesser,
) -> Play:
    """Play each entry at most once and record the state before every guess."""
    news = tuple(
        ArticleView(article.title, article.body if article.topic in persona.topics else None)
        for article in articles
        if article.published_date == puzzle.news_date
    )
    remaining = list(puzzle.entries)
    letters: dict[tuple[int, int], str] = {}
    attempts: list[Attempt] = []
    miss_streak = 0
    words_solved = 0

    while remaining and miss_streak < persona.miss_limit:
        entry = max(remaining, key=lambda item: sum(cell in letters for cell in entry_cells(item)))
        remaining.remove(entry)
        pattern = _pattern(entry, letters)
        guess = guesser(ClueView(entry.id, entry.candidate.clue, pattern), news).strip().upper()
        if not re.fullmatch("[A-Z]+", guess):
            guess = ""
        previous_streak = miss_streak
        if guess == entry.candidate.answer:
            letters.update(zip(entry_cells(entry), guess, strict=True))
            words_solved += 1
            miss_streak = 0
            outcome = "correct"
        else:
            miss_streak += 1
            outcome = "wrong" if guess else "blank"
        topic = entry.candidate.article.topic
        attempts.append(
            Attempt(
                word=entry.id,
                guess=guess,
                outcome=outcome,
                pattern_before=pattern,
                access="full" if topic in persona.topics else "headline",
                evidence=entry.candidate.evidence,
                topic=topic,
                miss_streak_before=previous_streak,
                miss_streak_after=miss_streak,
            )
        )

    return Play(
        persona=persona.id,
        attempts=tuple(attempts),
        unattempted=tuple(entry.id for entry in remaining),
        gave_up=miss_streak == persona.miss_limit,
        words_solved=words_solved,
    )
