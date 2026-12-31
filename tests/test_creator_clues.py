from dataclasses import replace
from pathlib import Path
import unittest

from crossword_engine.creator import build_puzzle
from crossword_engine.domain import Candidate, Term
from crossword_engine.news import load_corpus


class CreatorClueTests(unittest.TestCase):
    def test_avoids_cross_clue_leakage_and_prefers_unique_sources(self):
        fixture = Path(__file__).resolve().parents[1] / "examples" / "news.json"
        articles = load_corpus(fixture)
        trailer = next(article for article in articles if article.terms[0].answer == "TRAILER")
        album = next(article for article in articles if article.terms[0].answer == "ALBUM")
        remaining = tuple(article for article in articles if article is not trailer)

        revealing = Term("TRAILER", "The film preview released alongside the ALBUM", "headline")
        safe = Term("TRAILER", "The film preview announced in a roundup of albums", "headline")
        repeated_source = replace(trailer, url=album.url, terms=(safe,))
        separate_source = replace(trailer, terms=(revealing, safe))

        def predict(candidate: Candidate, _access: str, _crossing: str) -> float:
            # Difficulty alone would choose the revealing variant.
            return 0.01 if candidate.clue == safe.clue else 0.6875

        puzzle = build_puzzle((repeated_source, separate_source, *remaining), predict, puzzle_id="round-1")
        chosen = next(entry.candidate for entry in puzzle.entries if entry.candidate.answer == "TRAILER")

        self.assertEqual(chosen.clue, safe.clue)
        self.assertEqual(chosen.article.url, trailer.url)
