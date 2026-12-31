"""Run the five-day training loop with a frozen player."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any

from .domain import Article
from .policy import Policy
from .round_runner import run_round


TRAINING_ROUNDS = 5


@dataclass(frozen=True)
class TrainingResult:
    rounds: tuple[dict[str, Any], ...]
    initial_policy: dict[str, Any]
    final_policy: dict[str, Any]


def train(
    corpora: Iterable[tuple[Article, ...]],
    *,
    initial_policy: Policy | None = None,
) -> TrainingResult:
    """Validate all input dates, then train in chronological order."""
    corpora = tuple(corpora)
    if len(corpora) != TRAINING_ROUNDS:
        raise ValueError(f"Training requires exactly {TRAINING_ROUNDS} news corpora")

    dated_corpora: dict[date, tuple[Article, ...]] = {}
    for index, articles in enumerate(corpora, start=1):
        article_dates = {article.published_date for article in articles}
        if len(article_dates) != 1:
            raise ValueError(f"Training corpus {index} must contain articles from exactly one news date")
        news_date = article_dates.pop()
        try:
            day = date.fromisoformat(news_date)
        except ValueError as error:
            raise ValueError(f"Training corpus {index} has an invalid news date: {news_date}") from error
        if day.isoformat() != news_date:
            raise ValueError(f"Training corpus {index} must use a YYYY-MM-DD news date")
        if day in dated_corpora:
            raise ValueError(f"Training requires distinct news dates. Duplicate date: {news_date}")
        dated_corpora[day] = articles

    policy = initial_policy if initial_policy is not None else Policy()
    starting_snapshot = policy.to_dict()
    rounds = []
    for number, day in enumerate(sorted(dated_corpora), start=1):
        policy_before = policy.to_dict()
        try:
            result = run_round(dated_corpora[day], policy, puzzle_id=f"round-{number}", round_number=number)
            policy = Policy.from_dict(result["policy"])
        except ValueError as error:
            raise ValueError(f"Training round {number} ({day}) failed: {error}") from error
        rounds.append({**result, "policy_before": policy_before})

    return TrainingResult(tuple(rounds), starting_snapshot, policy.to_dict())
