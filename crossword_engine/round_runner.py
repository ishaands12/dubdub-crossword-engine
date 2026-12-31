"""Run one creator/play/learn cycle and build replayable artifacts."""

from dataclasses import asdict
from typing import Any

from .clues import annotate_articles
from .creator import build_puzzle, validate_puzzle
from .domain import PERSONAS, Article, Play, Puzzle
from .player import play
from .policy import Policy


def _puzzle_export(puzzle: Puzzle, plays: tuple[Play, ...]) -> dict[str, Any]:
    words = []
    for entry in puzzle.entries:
        candidate = entry.candidate
        article = candidate.article
        words.append({
            "id": entry.id,
            "direction": entry.direction,
            "row": entry.row,
            "col": entry.col,
            "answer": candidate.answer,
            "clue": candidate.clue,
            "topic": article.topic,
            "source": {
                "title": article.title,
                "url": article.url,
                "published_date": article.published_date,
            },
        })
    return {
        "puzzle_id": puzzle.puzzle_id,
        "news_date": puzzle.news_date,
        "grid": puzzle.grid,
        "words": words,
        "plays": [
            {
                "persona": played.persona,
                "attempts": [
                    {"word": attempt.word, "guess": attempt.guess}
                    for attempt in played.attempts
                ],
                "gave_up": played.gave_up,
                "words_solved": played.words_solved,
            }
            for played in plays
        ],
    }


def _play_events(puzzle: Puzzle, plays: tuple[Play, ...]) -> list[dict[str, Any]]:
    events = [{"type": "round_started", "puzzle_id": puzzle.puzzle_id, "news_date": puzzle.news_date}]
    for played in plays:
        events.append({"type": "play_started", "persona": played.persona})
        events.extend(
            {"type": "attempt", "persona": played.persona, **asdict(attempt)}
            for attempt in played.attempts
        )
        events.append({
            "type": "play_finished",
            "persona": played.persona,
            "gave_up": played.gave_up,
            "words_solved": played.words_solved,
            "unattempted": played.unattempted,
        })
    return [{"seq": sequence, **event} for sequence, event in enumerate(events, start=1)]


def evaluate_puzzle(
    articles: tuple[Article, ...],
    policy: Policy,
    *,
    puzzle_id: str,
) -> tuple[Puzzle, tuple[Play, ...]]:
    """Build and play a puzzle from a prepared candidate pool with a frozen policy."""
    puzzle = build_puzzle(articles, policy.predict, puzzle_id=puzzle_id)
    validate_puzzle(puzzle)
    return puzzle, tuple(play(puzzle, articles, persona) for persona in PERSONAS)


def run_round(
    articles: tuple[Article, ...],
    policy: Policy,
    *,
    puzzle_id: str,
    round_number: int,
) -> dict[str, Any]:
    puzzle, plays = evaluate_puzzle(annotate_articles(articles), policy, puzzle_id=puzzle_id)
    next_policy, changes = policy.update(plays)
    return {
        "puzzle": _puzzle_export(puzzle, plays),
        "events": _play_events(puzzle, plays),
        "policy": next_policy.to_dict(),
        "improvement": {
            "schema_version": 1,
            "round": round_number,
            "puzzle_id": puzzle.puzzle_id,
            "news_date": puzzle.news_date,
            "personas": [
                {
                    "persona": played.persona,
                    "words_solved": played.words_solved,
                    "attempted": len(played.attempts),
                    "gave_up": played.gave_up,
                }
                for played in plays
            ],
            "policy_changes": changes,
        },
    }
