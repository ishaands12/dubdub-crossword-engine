"""Ingest dated news and run the crossword learning harness."""

import argparse
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date, timedelta, timezone, tzinfo
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .domain import TOPICS, Article
from .evaluation import evaluate
from .ingest import ingest_day
from .news import load_corpus
from .policy import Policy
from .round_runner import run_round
from .training import TRAINING_ROUNDS, TrainingResult, train


def _write_json(path: Path, document: object) -> None:
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _require_new(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output path already exists: {path}")


@contextmanager
def _stage_directory(out: Path) -> Iterator[Path]:
    _require_new(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".crossword-", dir=out.parent) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        yield staging
        _require_new(out)
        staging.rename(out)


def _write_round(directory: Path, result: dict) -> None:
    for filename, key in (
        ("puzzle.json", "puzzle"),
        ("policy.json", "policy"),
        ("improvement.json", "improvement"),
    ):
        _write_json(directory / filename, result[key])
    transcript = "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in result["events"])
    (directory / "play.jsonl").write_text(transcript, encoding="utf-8")
    if "policy_before" in result:
        _write_json(directory / "policy-before.json", result["policy_before"])


def _write_training(
    out: Path,
    result: TrainingResult,
    corpora: tuple[tuple[Article, ...], ...],
) -> None:
    with _stage_directory(out) as staging:
        for record in result.rounds:
            directory = staging / record["puzzle"]["puzzle_id"]
            directory.mkdir()
            _write_round(directory, record)
        news = staging / "news"
        news.mkdir()
        for articles in corpora:
            _write_json(news / f"{articles[0].published_date}.json", _corpus_document(articles))
        _write_json(staging / "initial-policy.json", result.initial_policy)
        _write_json(staging / "policy.json", result.final_policy)
        _write_json(staging / "improvement.json", {
            "schema_version": 1,
            "rounds": [record["improvement"] for record in result.rounds],
        })


def _corpus_document(articles: tuple[Article, ...]) -> dict:
    return {"news_date": articles[0].published_date, "articles": [asdict(article) for article in articles]}


def _write_corpus(out: Path, articles: tuple[Article, ...]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".crossword-", dir=out.parent) as temporary:
        staging = Path(temporary) / "news.json"
        _write_json(staging, _corpus_document(articles))
        # The exclusive publication step leaves any existing corpus intact.
        out.hardlink_to(staging)


def _date(value: str) -> date:
    try:
        day = date.fromisoformat(value)
        if day.isoformat() == value:
            return day
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("use YYYY-MM-DD for dates")


def _positive_integer(value: str) -> int:
    try:
        number = int(value)
        if number > 0:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("use a positive integer")


def _publication_zone(value: str) -> tzinfo:
    if value == "UTC":
        return timezone.utc
    try:
        return ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise argparse.ArgumentTypeError("use an IANA time zone such as Asia/Kolkata") from error


def _source(value: str) -> tuple[str, str]:
    name, separator, topic = value.rpartition("=")
    if not separator or not name or topic not in TOPICS:
        raise argparse.ArgumentTypeError("use SOURCE=TOPIC with topic sports, entertainment, current_affairs, or other")
    return name, topic


def _add_source_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--section", action="append", type=_source, metavar="SLUG=TOPIC",
                         help="choose a Guardian section (repeatable)")
    command.add_argument("--feed", action="append", type=_source, metavar="URL=TOPIC",
                         help="choose an RSS or Atom feed (repeatable)")
    command.add_argument("--max-per-section", type=_positive_integer, default=4,
                         help="maximum articles per section or feed (default: 4)")
    command.add_argument("--timezone", type=_publication_zone, default=timezone.utc,
                         help="publication calendar time zone (default: UTC)")


def _fetch_day(day: date, args: argparse.Namespace) -> tuple[Article, ...]:
    articles = ingest_day(
        day,
        sections=dict(args.section) if args.section else None,
        feeds=dict(args.feed) if args.feed else None,
        max_per_section=args.max_per_section,
        publication_zone=args.timezone,
    )
    print(f"Fetched {len(articles)} articles for {day}", flush=True)
    return articles


def _load_policy(path: Path | None) -> Policy:
    if path is None:
        return Policy()
    return Policy.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _print_scores(record: dict) -> None:
    improvement = record["improvement"]
    scores = [
        f'{persona["persona"]} {persona["words_solved"]}/8'
        + (" (gave up)" if persona["gave_up"] else "")
        for persona in improvement["personas"]
    ]
    print(f'{improvement["news_date"]} — {", ".join(scores)}')


def _evaluate_command(args: argparse.Namespace) -> None:
    training_log = json.loads((args.training / "improvement.json").read_text(encoding="utf-8"))
    rounds = training_log.get("rounds") if isinstance(training_log, dict) else None
    if not isinstance(rounds, list) or any(
        not isinstance(record, dict) or not isinstance(record.get("news_date"), str) for record in rounds
    ):
        raise ValueError("Training improvement.json must contain dated rounds")
    training_dates = [record["news_date"] for record in rounds]
    if len(set(training_dates)) != TRAINING_ROUNDS or len(training_dates) != TRAINING_ROUNDS:
        raise ValueError("Expected a training log with five distinct news dates")
    result = evaluate(
        tuple(load_corpus(path) for path in args.news),
        baseline=_load_policy(args.training / "initial-policy.json"),
        trained=_load_policy(args.training / "policy.json"),
        training_dates=training_dates,
        required_date=(args.submission_date - timedelta(days=1)).isoformat(),
    )
    with _stage_directory(args.out) as staging:
        _write_json(staging / "comparison.json", {
            **result.comparisons,
            "submission_date": args.submission_date.isoformat(),
            "training_dates": sorted(training_dates),
        })
        for puzzle in result.puzzles:
            _write_json(staging / f'{puzzle["puzzle_id"]}.json', puzzle)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    round_command = commands.add_parser("round", help="create, play, and learn from one puzzle")
    round_command.add_argument("--news", required=True, type=Path, help="dated news corpus JSON")
    round_command.add_argument("--out", required=True, type=Path, help="new results directory")
    round_command.add_argument("--policy-in", type=Path, help="load a saved creator policy")
    round_command.add_argument("--round-number", type=_positive_integer, default=1)
    round_command.add_argument("--puzzle-id", help="defaults to round-N")

    ingest_command = commands.add_parser("ingest", help="save a one-day corpus from public news sources")
    ingest_command.add_argument("--date", required=True, type=_date)
    ingest_command.add_argument("--out", required=True, type=Path, help="new corpus JSON file")
    _add_source_options(ingest_command)

    train_command = commands.add_parser("train", help="train on five distinct news dates")
    inputs = train_command.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dates", type=_date, nargs=TRAINING_ROUNDS, help="fetch five dates from public news sources")
    inputs.add_argument("--news", type=Path, nargs=TRAINING_ROUNDS, help="load five dated corpus JSON files")
    train_command.add_argument("--out", required=True, type=Path, help="new training results directory")
    train_command.add_argument("--policy-in", type=Path, help="load a starting creator policy")
    _add_source_options(train_command)

    evaluate_command = commands.add_parser("evaluate", help="compare frozen policies on three unseen dates")
    evaluate_command.add_argument("--news", required=True, type=Path, nargs=3, help="three dated corpus JSON files")
    evaluate_command.add_argument("--training", required=True, type=Path, help="completed training results directory")
    evaluate_command.add_argument("--submission-date", required=True, type=_date, help="local submission date")
    evaluate_command.add_argument("--out", required=True, type=Path, help="new evaluation results directory")

    args = parser.parse_args()
    try:
        _require_new(args.out)
        if args.command == "ingest":
            _write_corpus(args.out, _fetch_day(args.date, args))
        elif args.command == "round":
            result = run_round(
                load_corpus(args.news),
                _load_policy(args.policy_in),
                puzzle_id=args.puzzle_id or f"round-{args.round_number}",
                round_number=args.round_number,
            )
            with _stage_directory(args.out) as staging:
                _write_round(staging, result)
            _print_scores(result)
        elif args.command == "train":
            initial_policy = _load_policy(args.policy_in)
            if args.dates:
                if len(set(args.dates)) != TRAINING_ROUNDS:
                    raise ValueError("Training requires five distinct news dates")
                corpora = tuple(_fetch_day(day, args) for day in sorted(args.dates))
            else:
                if args.section or args.feed or args.timezone is not timezone.utc:
                    raise ValueError("--section, --feed, and --timezone apply to --dates")
                corpora = tuple(load_corpus(path) for path in args.news)
            training = train(corpora, initial_policy=initial_policy)
            _write_training(args.out, training, corpora)
            for record in training.rounds:
                _print_scores(record)
        else:
            _evaluate_command(args)
    except (OSError, ValueError) as error:
        print(f"{args.command.capitalize()} failed: {error}", file=sys.stderr)
        return 1

    print(f"Saved {args.command} output to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
