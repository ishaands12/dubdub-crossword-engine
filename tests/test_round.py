import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from crossword_engine.creator import build_puzzle, validate_puzzle
from crossword_engine.domain import PERSONAS, Term
from crossword_engine.news import load_corpus
from crossword_engine.policy import Policy


PROJECT = Path(__file__).resolve().parents[1]
NEWS_FIXTURE = PROJECT / "examples" / "news.json"


class RoundTests(unittest.TestCase):
    def test_round_exports_valid_play_and_replays_exact_policy_counts(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "round-1"
            self.run_cli_round(NEWS_FIXTURE, output)

            puzzle = self.read_json(output / "puzzle.json")
            events = [json.loads(line) for line in (output / "play.jsonl").read_text().splitlines()]
            policy = self.read_json(output / "policy.json")
            improvement = self.read_json(output / "improvement.json")

        self.assertEqual(len(puzzle["grid"]), 9)
        self.assertTrue(all(len(row) == 9 for row in puzzle["grid"]))
        self.assertEqual(len(puzzle["words"]), 8)
        self.assertEqual(len({entry["answer"] for entry in puzzle["words"]}), 8)
        personas = [persona.id for persona in PERSONAS]
        self.assertEqual([played["persona"] for played in puzzle["plays"]], personas)
        self.assertEqual([played["persona"] for played in improvement["personas"]], personas)
        self.assertEqual([event["seq"] for event in events], list(range(1, len(events) + 1)))

        for entry in puzzle["words"]:
            row = entry["row"] - 1
            col = entry["col"] - 1
            if entry["direction"] == "down":
                actual = "".join(line[col] for line in puzzle["grid"][row:row + len(entry["answer"])])
            else:
                actual = puzzle["grid"][row][col:col + len(entry["answer"])]
            self.assertEqual(actual, entry["answer"])

        attempts = [event for event in events if event["type"] == "attempt"]
        counts = Policy().to_dict()
        for attempt in attempts:
            pattern = attempt["pattern_before"]
            crossing = "none" if pattern == "?" * len(pattern) else "some"
            key = f'{attempt["evidence"]}/{attempt["access"]}/{crossing}'
            outcome = "solved" if attempt["outcome"] == "correct" else "missed"
            counts["buckets"][key][outcome] += 1
        self.assertEqual(policy, counts)
        self.assertEqual(Policy.from_dict(policy).to_dict(), policy)

        for exported_play in puzzle["plays"]:
            persona = exported_play["persona"]
            persona_attempts = [attempt for attempt in attempts if attempt["persona"] == persona]
            self.assertEqual(
                exported_play["attempts"],
                [{"word": attempt["word"], "guess": attempt["guess"]} for attempt in persona_attempts],
            )
            self.assertEqual(
                exported_play["words_solved"],
                sum(attempt["outcome"] == "correct" for attempt in persona_attempts),
            )

    def test_round_excludes_unattempted_entries_and_updates_creator_selection(self):
        corpus = self.read_json(NEWS_FIXTURE)
        for article in corpus["articles"]:
            for term in article["terms"]:
                term["clue"] = "A clue with zzyzx wording"

        with TemporaryDirectory() as directory:
            news = Path(directory) / "news.json"
            news.write_text(json.dumps(corpus), encoding="utf-8")
            output = Path(directory) / "round-1"
            self.run_cli_round(news, output)

            events = [json.loads(line) for line in (output / "play.jsonl").read_text().splitlines()]
            policy = self.read_json(output / "policy.json")

        plays = {event["persona"]: event for event in events if event["type"] == "play_finished"}
        for persona in PERSONAS:
            played = plays[persona.id]
            self.assertTrue(played["gave_up"])
            self.assertEqual(played["words_solved"], 0)
            self.assertEqual(len(played["unattempted"]), 8 - persona.miss_limit)
            attempts = [
                event for event in events if event["type"] == "attempt" and event["persona"] == persona.id
            ]
            self.assertEqual(len(attempts), persona.miss_limit)
            self.assertTrue(all(event["outcome"] == "blank" for event in attempts))
            self.assertTrue(set(played["unattempted"]).isdisjoint(event["word"] for event in attempts))

        self.assertEqual(sum(bucket["solved"] for bucket in policy["buckets"].values()), 0)
        self.assertEqual(
            sum(bucket["missed"] for bucket in policy["buckets"].values()),
            sum(persona.miss_limit for persona in PERSONAS),
        )

        next_articles = []
        for article in load_corpus(NEWS_FIXTURE):
            changed = replace(article, published_date="2026-12-31")
            if any(term.answer == "WICKET" for term in article.terms):
                changed = replace(
                    changed,
                    title="Northbridge wins opening cricket match after final wicket",
                    terms=(*changed.terms, Term("WICKET", "Dismissal that sealed Northbridge's opener", "headline")),
                )
            next_articles.append(changed)

        next_corpus = tuple(next_articles)
        baseline = build_puzzle(next_corpus, Policy().predict, puzzle_id="round-2")
        learned = build_puzzle(next_corpus, Policy.from_dict(policy).predict, puzzle_id="round-2")
        validate_puzzle(baseline)
        validate_puzzle(learned)
        baseline_wicket = next(entry.candidate for entry in baseline.entries if entry.candidate.answer == "WICKET")
        learned_wicket = next(entry.candidate for entry in learned.entries if entry.candidate.answer == "WICKET")
        self.assertEqual(baseline_wicket.evidence, "body")
        self.assertEqual(learned_wicket.evidence, "headline")

    def run_cli_round(self, news: Path, output: Path) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "crossword_engine", "round", "--news", str(news), "--out", str(output)],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @staticmethod
    def read_json(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8"))
