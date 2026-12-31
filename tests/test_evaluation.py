from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from crossword_engine.clues import annotate_articles
from crossword_engine.evaluation import evaluate
from crossword_engine.news import load_corpus
from crossword_engine.policy import Policy
from crossword_engine.round_runner import evaluate_puzzle


NEWS_FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "news.json"


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        articles = load_corpus(NEWS_FIXTURE)
        cls.corpora = tuple(
            tuple(replace(article, published_date=f"2026-12-{day:02}") for article in articles)
            for day in (18, 21, 24)
        )

    def test_identical_frozen_policies_share_candidates_and_produce_zero_delta(self):
        baseline = Policy()
        original = baseline.to_dict()
        trained = Policy.from_dict(original)

        with (
            patch("crossword_engine.evaluation.annotate_articles", wraps=annotate_articles) as annotator,
            patch("crossword_engine.evaluation.evaluate_puzzle", wraps=evaluate_puzzle) as evaluator,
            patch.object(Policy, "update", side_effect=AssertionError("Evaluation must stay frozen")),
        ):
            result = evaluate(
                reversed(self.corpora),
                baseline=baseline,
                trained=trained,
                training_dates={"2026-12-01"},
                required_date="2026-12-24",
            )

        self.assertEqual(annotator.call_count, 3)
        self.assertEqual(evaluator.call_count, 6)
        metric_totals = {"target_hits": 0, "distance_from_target_band": 0, "early_stops": 0}
        for index, day in enumerate(("2026-12-18", "2026-12-21", "2026-12-24")):
            with self.subTest(day=day):
                left, right = evaluator.call_args_list[2 * index:2 * index + 2]
                self.assertIs(left.args[0], right.args[0])
                self.assertIs(left.args[1], baseline)
                self.assertIs(right.args[1], trained)

                puzzle = result.puzzles[index]
                comparison = result.comparisons["dates"][index]
                self.assertEqual(puzzle["puzzle_id"], f"final-{index + 1}")
                self.assertEqual(puzzle["news_date"], day)
                self.assertEqual(len(puzzle["words"]), 8)
                self.assertEqual(comparison["news_date"], day)
                self.assertEqual(comparison["baseline"], comparison["trained"])
                self.assertEqual([play["miss_limit"] for play in comparison["trained"]["personas"]], [3, 4, 6])
                for play in puzzle["plays"]:
                    solved = play["words_solved"]
                    metric_totals["target_hits"] += 5 <= solved <= 6
                    metric_totals["distance_from_target_band"] += max(5 - solved, solved - 6, 0)
                    metric_totals["early_stops"] += play["gave_up"] and len(play["attempts"]) < 8

        self.assertEqual(result.comparisons["baseline"], metric_totals)
        self.assertEqual(result.comparisons["trained"], metric_totals)
        self.assertEqual(result.comparisons["delta"], dict.fromkeys(metric_totals, 0))
        self.assertEqual(baseline.to_dict(), original)
        self.assertEqual(trained.to_dict(), original)

    def test_rejects_leakage_missing_required_date_and_invalid_cardinality_before_play(self):
        mixed = (*self.corpora[:2], (*self.corpora[2], self.corpora[0][0]))
        duplicate = (*self.corpora[:2], self.corpora[0])
        for corpora, training_dates, required_date, error in (
            (self.corpora, {"2026-12-24"}, "2026-12-18", "overlaps with training"),
            (self.corpora, set(), "2026-12-25", "include required date"),
            (self.corpora[:2], set(), "2026-12-18", "exactly 3"),
            (mixed, set(), "2026-12-18", "exactly one news date"),
            (duplicate, set(), "2026-12-18", "Duplicate date"),
        ):
            with (
                self.subTest(error=error),
                patch("crossword_engine.evaluation.annotate_articles") as annotator,
                patch("crossword_engine.evaluation.evaluate_puzzle") as evaluator,
            ):
                with self.assertRaisesRegex(ValueError, error):
                    evaluate(
                        corpora,
                        baseline=Policy(),
                        trained=Policy(),
                        training_dates=training_dates,
                        required_date=required_date,
                    )
                annotator.assert_not_called()
                evaluator.assert_not_called()
