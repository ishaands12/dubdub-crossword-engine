from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from crossword_engine.news import load_corpus
from crossword_engine.policy import Policy
from crossword_engine.training import train


NEWS_FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "news.json"


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        articles = load_corpus(NEWS_FIXTURE)
        cls.corpora = tuple(
            tuple(replace(article, published_date=f"2026-12-{day:02}") for article in articles)
            for day in range(1, 6)
        )

    def test_training_accumulates_recorded_guesses_across_five_days(self):
        starting_state = Policy().to_dict()
        starting_state["buckets"]["body/headline/none"]["missed"] = 3
        initial_policy = Policy.from_dict(starting_state)
        result = train(reversed(self.corpora), initial_policy=initial_policy)

        self.assertEqual(len(result.rounds), 5)
        self.assertEqual(result.initial_policy, starting_state)
        self.assertEqual(initial_policy.to_dict(), starting_state)

        replayed = deepcopy(starting_state)
        for index, round_output in enumerate(result.rounds, start=1):
            with self.subTest(round=index):
                self.assertEqual(round_output["puzzle"]["puzzle_id"], f"round-{index}")
                self.assertEqual(round_output["puzzle"]["news_date"], f"2026-12-{index:02}")
                self.assertEqual(round_output["improvement"]["round"], index)
                self.assertEqual(round_output["policy_before"], replayed)

                attempts = [event for event in round_output["events"] if event["type"] == "attempt"]
                self.assertTrue(attempts)
                for attempt in attempts:
                    pattern = attempt["pattern_before"]
                    crossing = "none" if pattern == "?" * len(pattern) else "some"
                    bucket = f'{attempt["evidence"]}/{attempt["access"]}/{crossing}'
                    outcome = "solved" if attempt["outcome"] == "correct" else "missed"
                    replayed["buckets"][bucket][outcome] += 1
                self.assertEqual(round_output["policy"], replayed)

        self.assertEqual(result.final_policy, replayed)

    def test_invalid_later_day_fails_before_any_puzzles_are_created(self):
        duplicate_day = (*self.corpora[:4], self.corpora[0])
        mixed_dates = (*self.corpora[:4], (*self.corpora[4], self.corpora[0][0]))
        empty_day = (*self.corpora[:4], ())
        for corpora, message in (
            (self.corpora[:4], "exactly 5"),
            (duplicate_day, "Duplicate date"),
            (mixed_dates, "exactly one news date"),
            (empty_day, "exactly one news date"),
        ):
            with self.subTest(message=message), patch("crossword_engine.training.run_round") as runner:
                with self.assertRaisesRegex(ValueError, message):
                    train(corpora)
                runner.assert_not_called()

    def test_round_failure_reports_round_number_and_date(self):
        with patch("crossword_engine.training.run_round", side_effect=ValueError("no layout")):
            with self.assertRaisesRegex(ValueError, r"round 1 \(2026-12-01\) failed: no layout"):
                train(reversed(self.corpora))
