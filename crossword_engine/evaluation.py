"""Compare two frozen creator policies on the same unseen news dates."""

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any

from .clues import annotate_articles
from .domain import PERSONAS, Article, Play
from .policy import Policy
from .round_runner import _puzzle_export, evaluate_puzzle


_EVALUATION_DAYS = 3
_TARGET_LOW = 5
_TARGET_HIGH = 6
_METRICS = ("target_hits", "distance_from_target_band", "early_stops")
_MISS_LIMITS = {persona.id: persona.miss_limit for persona in PERSONAS}


@dataclass(frozen=True)
class EvaluationResult:
    comparisons: dict[str, Any]
    puzzles: tuple[dict[str, Any], ...]


def _date_from_iso(value: str, label: str) -> date:
    try:
        day = date.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a YYYY-MM-DD date: {value!r}") from error
    if day.isoformat() != value:
        raise ValueError(f"{label} must be a YYYY-MM-DD date: {value!r}")
    return day


def _summarize(plays: tuple[Play, ...]) -> dict[str, Any]:
    personas = [
        {
            "persona": played.persona,
            "words_solved": played.words_solved,
            "attempted": len(played.attempts),
            "miss_limit": _MISS_LIMITS[played.persona],
            "gave_up": played.gave_up,
        }
        for played in plays
    ]
    return {
        "personas": personas,
        "target_hits": sum(_TARGET_LOW <= played.words_solved <= _TARGET_HIGH for played in plays),
        "distance_from_target_band": sum(
            max(_TARGET_LOW - played.words_solved, played.words_solved - _TARGET_HIGH, 0)
            for played in plays
        ),
        "early_stops": sum(played.gave_up and bool(played.unattempted) for played in plays),
    }


def evaluate(
    corpora: Iterable[tuple[Article, ...]],
    *,
    baseline: Policy,
    trained: Policy,
    training_dates: Collection[str],
    required_date: str,
) -> EvaluationResult:
    """Generate three trained puzzles and compare results using shared candidate pools."""
    corpora = tuple(corpora)
    if len(corpora) != _EVALUATION_DAYS:
        raise ValueError(f"Evaluation requires exactly {_EVALUATION_DAYS} news corpora")
    required_day = _date_from_iso(required_date, "Required evaluation date")
    training_days = {_date_from_iso(value, "Training date") for value in training_dates}
    dated_corpora: dict[date, tuple[Article, ...]] = {}
    for index, articles in enumerate(corpora, start=1):
        dates = {article.published_date for article in articles}
        if len(dates) != 1:
            raise ValueError(f"Evaluation corpus {index} must contain articles from exactly one news date")
        day = _date_from_iso(dates.pop(), f"Evaluation corpus {index} news date")
        if day in training_days:
            raise ValueError(f"Evaluation date {day} overlaps with training")
        if day in dated_corpora:
            raise ValueError(f"Evaluation requires distinct news dates. Duplicate date: {day}")
        dated_corpora[day] = articles
    if required_day not in dated_corpora:
        raise ValueError(f"Evaluation must include required date {required_date}")

    comparisons = []
    puzzles = []
    for index, day in enumerate(sorted(dated_corpora), start=1):
        try:
            annotated = annotate_articles(dated_corpora[day])
            _, baseline_plays = evaluate_puzzle(annotated, baseline, puzzle_id=f"baseline-{index}")
            trained_puzzle, trained_plays = evaluate_puzzle(annotated, trained, puzzle_id=f"final-{index}")
        except ValueError as error:
            raise ValueError(f"Evaluation failed for {day}: {error}") from error
        puzzles.append(_puzzle_export(trained_puzzle, trained_plays))
        comparisons.append({
            "news_date": day.isoformat(),
            "baseline": _summarize(baseline_plays),
            "trained": _summarize(trained_plays),
        })

    baseline_totals = {metric: sum(row["baseline"][metric] for row in comparisons) for metric in _METRICS}
    trained_totals = {metric: sum(row["trained"][metric] for row in comparisons) for metric in _METRICS}
    return EvaluationResult(
        comparisons={
            "schema_version": 1,
            "required_date": required_date,
            "dates": comparisons,
            "baseline": baseline_totals,
            "trained": trained_totals,
            "delta": {metric: trained_totals[metric] - baseline_totals[metric] for metric in _METRICS},
        },
        puzzles=tuple(puzzles),
    )
