"""Exercise the file checker with synthetic puzzles and deliberately broken records."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_puzzle import main, validate_plays, validate_puzzle
from crossword_engine.news import load_corpus
from crossword_engine.policy import Policy
from crossword_engine.round_runner import run_round


class PlayCheckTests(unittest.TestCase):
    def setUp(self):
        self.answers = {f"{i}A": word for i, word in enumerate(
            ("FOOTBALL", "BASEBALL", "HOCKEY", "GAMES", "CRICKET", "TENNIS", "SWIMMING", "GOLF"), 1
        )}
        self.plays = [
            {"persona": name, "attempts": [{"word": word, "guess": answer}
                                           for word, answer in self.answers.items()],
             "gave_up": False, "words_solved": 8}
            for name in ("sports_fan", "entertainment_fan", "current_affairs_fan")
        ]

    def test_all_cutoffs_include_blanks_and_wrong_answers(self):
        for play, limit in zip(self.plays, (3, 4, 6), strict=True):
            play.update(attempts=play["attempts"][:limit], gave_up=True, words_solved=0)
            for attempt in play["attempts"]:
                attempt["guess"] = ""
            play["attempts"][0]["guess"] = "WRONG"
        validate_plays(self.plays, self.answers)
        self.plays[0]["attempts"].append({"word": "4A", "guess": "GAMES"})
        with self.assertRaisesRegex(ValueError, "after giving up"):
            validate_plays(self.plays, self.answers)

    def test_correct_guess_resets_streak_and_final_miss_can_trigger_cutoff(self):
        sports = self.plays[0]
        for index in (0, 1, 5, 6, 7):
            sports["attempts"][index]["guess"] = ""
        sports.update(words_solved=3, gave_up=True)
        validate_plays(self.plays, self.answers)
        sports["gave_up"] = False
        with self.assertRaisesRegex(ValueError, "gave_up"):
            validate_plays(self.plays, self.answers)

    def test_rejects_incorrect_words_solved(self):
        self.plays[0]["words_solved"] = 6
        with self.assertRaisesRegex(ValueError, "words_solved"):
            validate_plays(self.plays, self.answers)


class FileCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "examples/news.json"
        result = run_round(load_corpus(path), Policy(), puzzle_id="final-1", round_number=1)
        cls.raw = json.dumps(result["puzzle"])

    def test_rejects_invalid_fields_and_grid(self):
        validate_puzzle(json.loads(self.raw))
        for field, invalid in (
            ("id", "98D"), ("row", True), ("col", 0), ("answer", "ab"),
            ("topic", "unknown"), ("clue", ""), ("source", None),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                puzzle = json.loads(self.raw)
                puzzle["words"][0][field] = invalid
                validate_puzzle(puzzle)
        puzzle = json.loads(self.raw)
        puzzle["words"][0]["source"]["published_date"] = "2020-02-01"
        with self.assertRaisesRegex(ValueError, "published_date"):
            validate_puzzle(puzzle)
        puzzle = json.loads(self.raw)
        puzzle["grid"][0] = "#########"
        with self.assertRaises(ValueError):
            validate_puzzle(puzzle)

    def test_batch_rejects_duplicate_dates_missing_required_day_and_malformed_json(self):
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f"final-{n}.json" for n in (1, 2, 3)]
            original_day = json.loads(self.raw)["news_date"]
            for n, path in enumerate(paths, 1):
                path.write_text(self.raw.replace("final-1", path.stem).replace(original_day, f"2026-12-{27+n}"))
            def check(day):
                args = ["check_puzzle.py", "--submission-date", day, *map(str, paths)]
                with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    return main()

            self.assertEqual(check("2026-12-31"), 0)
            self.assertEqual(check("2027-01-01"), 1)
            paths[1].write_text(paths[1].read_text().replace("2026-12-29", "2026-12-28"))
            self.assertEqual(check("2026-12-31"), 1)
            paths[0].write_text("{")
            self.assertEqual(check("2026-12-31"), 1)
