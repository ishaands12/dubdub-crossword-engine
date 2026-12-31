"""Independent local checker based on the dubdub assignment PDF, pages 1–4.

Run with Python 3.11+. The default checks need only a puzzle JSON file.
Optional --news-dir verifies the engine's generated clues and persona transcripts.
"""

import argparse
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlsplit


LIMITS = {"sports_fan": 3, "entertainment_fan": 4, "current_affairs_fan": 6}
TOPICS = {"sports", "entertainment", "current_affairs", "other"}
FINAL_IDS = {"final-1", "final-2", "final-3"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reject_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def required_text(record, key, path):
    value = record.get(key)
    require(isinstance(value, str) and value.strip(), f"{path}.{key} must be a nonempty string")
    return value


def calendar_day(value):
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid calendar date {value!r}") from exc
    require(parsed.isoformat() == value, f"expected YYYY-MM-DD, got {value!r}")
    return parsed


def grid_entries(grid):
    """Derive maximal runs and shared start numbers directly from the solution."""
    require(isinstance(grid, list) and len(grid) == 9, "grid must have nine rows")
    for index, line in enumerate(grid, 1):
        require(isinstance(line, str) and re.fullmatch(r"[A-Z#]{9}", line),
                f"grid row {index} must have nine uppercase letters or # cells")

    entries = {}
    cells = {}
    number = 0
    for row in range(9):
        for col in range(9):
            if grid[row][col] == "#":
                continue
            starts_here = False
            for direction, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if row >= dr and col >= dc and grid[row - dr][col - dc] != "#":
                    continue
                r, c = row, col
                run = []
                while r < 9 and c < 9 and grid[r][c] != "#":
                    run.append((r, c))
                    r += dr
                    c += dc
                if len(run) == 1:
                    continue
                require(len(run) >= 3, f"two-letter {direction} run at ({row + 1}, {col + 1})")
                if not starts_here:
                    number += 1
                    starts_here = True
                word_id = f"{number}{direction[0].upper()}"
                answer = "".join(grid[r][c] for r, c in run)
                entries[word_id] = (direction, row + 1, col + 1, answer)
                cells[word_id] = set(run)

    require(len(entries) == 8, f"grid has {len(entries)} entries, expected eight")
    occupied = set().union(*cells.values())
    require(len(occupied) == sum(len(line) - line.count("#") for line in grid),
            "grid has an isolated filled cell")
    reached = {next(iter(entries))}
    while True:
        linked = {key for key in cells if any(cells[key] & cells[seen] for seen in reached)}
        if linked == reached:
            break
        reached = linked
    require(reached == set(entries), "all eight entries must connect through crossings")
    return entries


def validate_words(words, grid, news_date):
    require(isinstance(words, list) and len(words) == 8, "words must contain eight entries")
    entries = grid_entries(grid)
    answers = {}
    for index, word in enumerate(words):
        path = f"words[{index}]"
        require(isinstance(word, dict), f"{path} must be an object")
        key = required_text(word, "id", path)
        require(key in entries and key not in answers, f"{path}.id is unknown or repeated: {key}")
        direction, row, col, answer = entries[key]
        for field, expected in (("direction", direction), ("row", row), ("col", col), ("answer", answer)):
            value = word.get(field)
            require(type(value) is type(expected) and value == expected,
                    f"{path}.{field} must match grid entry {key}, expected {expected!r}")
        require(answer not in answers.values(), f"repeated answer {answer}")
        answers[key] = answer
        required_text(word, "clue", path)
        require(required_text(word, "topic", path) in TOPICS, f"{path}.topic is invalid")
        source = word.get("source")
        require(isinstance(source, dict), f"{path}.source must be an object")
        required_text(source, "title", f"{path}.source")
        url = required_text(source, "url", f"{path}.source")
        address = urlsplit(url)
        require(address.scheme in {"http", "https"} and address.hostname and not re.search(r"\s", url),
                f"{path}.source.url must be an absolute HTTP(S) URL")
        require(source.get("published_date") == news_date, f"{path}.source.published_date must equal news_date")
    return answers


def validate_plays(plays, answers):
    require(isinstance(plays, list) and len(plays) == 3, "plays must contain all three personas")
    seen = set()
    for index, play in enumerate(plays):
        require(isinstance(play, dict), f"plays[{index}] must be an object")
        persona = required_text(play, "persona", f"plays[{index}]")
        require(persona in LIMITS and persona not in seen, f"unknown or repeated persona {persona!r}")
        seen.add(persona)
        attempts = play.get("attempts")
        require(isinstance(attempts, list), f"{persona}.attempts must be an array")
        streak = 0
        solved = set()
        attempted = set()
        for number, attempt in enumerate(attempts, 1):
            path = f"{persona} attempt {number}"
            require(streak < LIMITS[persona], f"{path} occurs after giving up")
            require(isinstance(attempt, dict), f"{path} must be an object")
            key = required_text(attempt, "word", path)
            require(key in answers, f"{path} references unknown entry {key}")
            require(key not in attempted, f"{path} repeats entry {key} in this single-attempt engine")
            attempted.add(key)
            guess = attempt.get("guess")
            require(isinstance(guess, str), f"{path}.guess must be a string (empty for a blank)")
            if guess == answers[key]:
                solved.add(key)
                streak = 0
            else:
                streak += 1
        stopped = streak == LIMITS[persona]
        require(play.get("gave_up") is stopped, f"{persona}.gave_up must be {stopped}")
        require(stopped or attempted == set(answers), f"{persona} stopped before the miss limit")
        require(type(play.get("words_solved")) is int and play["words_solved"] == len(solved),
                f"{persona}.words_solved must be {len(solved)}")


def validate_puzzle(puzzle):
    require(isinstance(puzzle, dict), "puzzle must be a JSON object")
    require(required_text(puzzle, "puzzle_id", "puzzle") in FINAL_IDS, "expected final-1, final-2 or final-3")
    calendar_day(puzzle.get("news_date"))
    answers = validate_words(puzzle.get("words"), puzzle.get("grid"), puzzle["news_date"])
    validate_plays(puzzle.get("plays"), answers)


def verify_saved_news(puzzle, directory):
    """Additional engine-specific check against the saved held-out corpus."""
    from dataclasses import replace

    from crossword_engine.clues import annotate_articles
    from crossword_engine.creator import _is_grounded
    from crossword_engine.domain import PERSONAS, Candidate, Entry, Puzzle
    from crossword_engine.news import load_corpus
    from crossword_engine.player import play
    from crossword_engine.round_runner import _puzzle_export

    day = puzzle["news_date"]
    raw = load_corpus(directory / f"{day}.json")
    articles = annotate_articles(tuple(replace(article, terms=()) for article in raw))
    candidates = {
        (a.url, a.title, a.published_date, a.topic, t.answer, t.clue): Candidate(t.answer, t.clue, t.evidence, a)
        for a in articles for t in a.terms
    }
    entries = []
    for word in puzzle["words"]:
        source = word["source"]
        key = (source["url"], source["title"], day, word["topic"], word["answer"], word["clue"])
        require(key in candidates and _is_grounded(candidates[key]), f"{word['id']} does not match a candidate from the saved news")
        entries.append(Entry(word["id"], word["direction"], word["row"], word["col"], candidates[key]))
    board = Puzzle(puzzle["puzzle_id"], day, tuple(puzzle["grid"]), tuple(entries))
    plays = tuple(play(board, articles, persona) for persona in PERSONAS)
    expected = {p["persona"]: p for p in _puzzle_export(board, plays)["plays"]}
    for record in puzzle["plays"]:
        require(record == expected[record["persona"]], f"{record['persona']} differs from the recorded-news replay")


def main():
    parser = argparse.ArgumentParser(description="Local PDF-based crossword checker (unofficial)")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--news-dir", type=Path, help="check clue provenance and replay from YYYY-MM-DD.json files")
    parser.add_argument("--submission-date", type=calendar_day, help="check a complete set includes the previous day")
    args = parser.parse_args()
    failed = False
    ids, days = set(), set()
    for path in args.files:
        try:
            puzzle = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object,
                                parse_constant=reject_constant)
            validate_puzzle(puzzle)
            if args.news_dir:
                verify_saved_news(puzzle, args.news_dir)
            key, day = puzzle["puzzle_id"], puzzle["news_date"]
            require(key not in ids, f"duplicate puzzle ID {key}")
            require(day not in days, f"duplicate news date {day}")
            ids.add(key)
            days.add(day)
            scores = ", ".join(f'{p["persona"]} {p["words_solved"]}/8' for p in puzzle["plays"])
            print(f"PASS {path} ({day}) — {scores}")
        except (OSError, ValueError, RecursionError) as error:
            print(f"FAIL {path}: {error}", file=sys.stderr)
            failed = True
    if args.submission_date and not failed:
        if ids != FINAL_IDS:
            print("FAIL submission requires final-1, final-2 and final-3", file=sys.stderr)
            return 1
        if args.submission_date == date.min:
            print("FAIL submission date must have a preceding day", file=sys.stderr)
            return 1
        yesterday = (args.submission_date - timedelta(days=1)).isoformat()
        if yesterday not in days:
            print(f"FAIL missing news from {yesterday}", file=sys.stderr)
            return 1
        if any(day >= args.submission_date.isoformat() for day in days):
            print("FAIL news must precede the submission date", file=sys.stderr)
            return 1
        print(f"PASS three distinct dates including {yesterday}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
