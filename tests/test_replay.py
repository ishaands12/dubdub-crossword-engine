"""Replay the submitted five-day run from recorded persona guesses alone."""

import json
from pathlib import Path
import unittest

from crossword_engine.domain import PERSONAS, Attempt, Play
from crossword_engine.policy import Policy


REPLAY = Path(__file__).resolve().parents[1] / "examples" / "replay"


def read_json(name):
    return json.loads((REPLAY / name).read_text(encoding="utf-8"))


class ReplayTests(unittest.TestCase):
    def test_all_five_logged_rounds_reproduce_the_creator_policy(self):
        policy = Policy.from_dict(read_json("initial-policy.json"))
        rounds = read_json("improvement.json")["rounds"]
        self.assertEqual(len(rounds), 5)
        observations = 0
        for number, record in enumerate(rounds, start=1):
            with self.subTest(day=record["news_date"]):
                path = REPLAY / f"round-{number}.jsonl"
                events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(events[0]["news_date"], record["news_date"])
                plays = []
                for persona in PERSONAS:
                    attempts = []
                    for event in events:
                        if event["type"] == "attempt" and event["persona"] == persona.id:
                            attempts.append(Attempt(**{
                                key: value for key, value in event.items()
                                if key not in {"type", "seq", "persona"}
                            }))
                    solved = sum(attempt.outcome == "correct" for attempt in attempts)
                    gave_up = attempts[-1].miss_streak_after == persona.miss_limit
                    plays.append(Play(persona.id, tuple(attempts), (), gave_up, solved))
                    observations += len(attempts)
                self.assertEqual(record["personas"], [
                    {"persona": play.persona, "words_solved": play.words_solved,
                     "attempted": len(play.attempts), "gave_up": play.gave_up}
                    for play in plays
                ])
                policy, changes = policy.update(tuple(plays))
                self.assertEqual(changes, record["policy_changes"])
        self.assertEqual(observations, 120)
        self.assertEqual(policy.to_dict(), read_json("policy.json"))
