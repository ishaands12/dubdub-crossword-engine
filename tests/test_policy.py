import json
import unittest

from crossword_engine.domain import Attempt, Play
from crossword_engine.policy import Policy


class PolicyTests(unittest.TestCase):
    def test_pools_observed_attempts_and_skips_entries_after_giving_up(self):
        prior = Policy()
        plays = (
            Play(
                persona="sports_fan",
                gave_up=True,
                words_solved=0,
                unattempted=("4D", "5A"),
                attempts=(
                    Attempt("1A", "", "blank", "????", "headline", "body", "entertainment", 0, 1),
                    Attempt("2D", "PLAY", "wrong", "????", "headline", "body", "entertainment", 1, 2),
                    Attempt("3A", "", "blank", "????", "headline", "body", "entertainment", 2, 3),
                ),
            ),
            Play(
                persona="current_affairs_fan",
                gave_up=False,
                words_solved=1,
                unattempted=(),
                attempts=(
                    Attempt("3A", "TUNE", "correct", "????", "headline", "body", "entertainment", 0, 0),
                    Attempt("4D", "", "blank", "T???", "headline", "body", "entertainment", 0, 1),
                ),
            ),
        )

        updated, changes = prior.update(plays)

        bucket = "body/headline/none"
        self.assertEqual(prior.to_dict()["buckets"][bucket], {"solved": 0, "missed": 0})
        self.assertEqual(updated.to_dict()["buckets"][bucket], {"solved": 1, "missed": 3})
        self.assertEqual(updated.to_dict()["buckets"]["body/headline/some"], {"solved": 0, "missed": 1})
        self.assertEqual([change["crossing"] for change in changes], ["none", "some"])
        self.assertEqual(changes[0]["after"]["predicted_solve_rate"], 0.25)
        self.assertLess(changes[1]["after"]["predicted_solve_rate"], 0.35)
        self.assertEqual(Policy.from_dict(json.loads(json.dumps(updated.to_dict()))), updated)

    def test_rejects_invalid_counts(self):
        for invalid_value in (-1, True, 0.5):
            with self.subTest(invalid_value=invalid_value):
                snapshot = Policy().to_dict()
                snapshot["buckets"]["body/headline/none"]["missed"] = invalid_value
                with self.assertRaisesRegex(ValueError, "nonnegative integer counts"):
                    Policy.from_dict(snapshot)
