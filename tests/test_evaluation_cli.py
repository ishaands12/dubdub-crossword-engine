"""Exercise held-out evaluation through its command-line entry point."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from crossword_engine.policy import Policy


PROJECT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT / "examples" / "news.json"


class EvaluationCLITests(unittest.TestCase):
    def test_publishes_three_final_files_and_scores_the_same_exported_plays(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dates = ("2025-03-11", "2025-03-08", "2025-03-10")
            paths, training = self._inputs(root, dates)
            out = root / "evaluation"
            result = self._evaluate(paths, training, out, "2025-03-12")
            self.assertEqual(result.returncode, 0, result.stderr)

            self.assertEqual(
                {file.name for file in out.iterdir()},
                {"comparison.json", "final-1.json", "final-2.json", "final-3.json"},
            )
            comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(comparison["required_date"], "2025-03-11")
            self.assertEqual([row["news_date"] for row in comparison["dates"]], sorted(dates))
            expected = dict.fromkeys(("target_hits", "distance_from_target_band", "early_stops"), 0)
            for index, day in enumerate(sorted(dates), start=1):
                puzzle = json.loads((out / f"final-{index}.json").read_text(encoding="utf-8"))
                self.assertEqual(puzzle["puzzle_id"], f"final-{index}")
                self.assertEqual(puzzle["news_date"], day)
                self.assertTrue(all(word["source"]["published_date"] == day for word in puzzle["words"]))
                for play in puzzle["plays"]:
                    solved = play["words_solved"]
                    expected["target_hits"] += 5 <= solved <= 6
                    expected["distance_from_target_band"] += max(5 - solved, solved - 6, 0)
                    expected["early_stops"] += play["gave_up"] and len(play["attempts"]) < 8
            self.assertEqual(comparison["trained"], expected)
            self.assertEqual(comparison["baseline"], expected)
            self.assertEqual(comparison["delta"], dict.fromkeys(expected, 0))

    def test_missing_day_before_submission_publishes_no_artifacts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths, training = self._inputs(root, ("2025-03-08", "2025-03-10", "2025-03-11"))
            out = root / "evaluation"
            result = self._evaluate(paths, training, out, "2025-03-13")
            self.assertEqual(result.returncode, 1)
            self.assertIn("include required date 2025-03-12", result.stderr)
            self.assertFalse(out.exists())

    @staticmethod
    def _inputs(root, dates):
        training = root / "training"
        training.mkdir()
        for filename in ("initial-policy.json", "policy.json"):
            (training / filename).write_text(json.dumps(Policy().to_dict()), encoding="utf-8")
        history = {"rounds": [{"news_date": f"2025-03-0{day}"} for day in range(1, 6)]}
        (training / "improvement.json").write_text(json.dumps(history), encoding="utf-8")

        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        paths = []
        for day in dates:
            fixture["news_date"] = day
            for article in fixture["articles"]:
                article["published_date"] = day
            file = root / f"{day}.json"
            file.write_text(json.dumps(fixture), encoding="utf-8")
            paths.append(file)
        return paths, training

    @staticmethod
    def _evaluate(paths, training, out, submission_date):
        return subprocess.run(
            [
                sys.executable, "-m", "crossword_engine", "evaluate",
                "--news", *map(str, paths),
                "--training", str(training),
                "--submission-date", submission_date,
                "--out", str(out),
            ],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            check=False,
        )
