import re
import unittest

from crossword_engine.clues import annotate_articles
from crossword_engine.creator import _is_grounded
from crossword_engine.domain import Article, Candidate, Term


def article(title, body, terms=()):
    return Article(title, "https://example.test/story", "2026-12-30", "current_affairs", body, terms)


class AnnotateArticlesTests(unittest.TestCase):
    def test_keeps_curated_terms_and_source_records(self):
        curated = article(
            "River cleanup begins", "Volunteers gather to clear the river.",
            (Term("RIVER", "Waterway getting a cleanup", "headline"),),
        )
        raw = article(
            "Council approves redevelopment budget",
            "Council members set the budget. Volunteers planted willows in the garden.",
        )
        kept, generated = annotate_articles((curated, raw))

        self.assertIs(kept, curated)
        self.assertEqual(generated.title, raw.title)
        self.assertEqual(generated.url, raw.url)
        self.assertEqual(generated.published_date, raw.published_date)
        self.assertEqual(generated.topic, raw.topic)
        self.assertEqual(generated.body, raw.body)
        self.assertEqual(raw.terms, ())
        self.assertEqual({term.evidence for term in generated.terms}, {"headline", "body"})
        self.assertEqual(generated, annotate_articles((raw,))[0])
        for term in generated.terms:
            self.assertTrue(_is_grounded(Candidate(term.answer, term.clue, term.evidence, generated)))
            if term.evidence == "body":
                self.assertNotIn(term.answer, re.findall(r"[A-Z]+", generated.title.upper()))

    def test_masks_all_visible_occurrences_of_the_answer(self):
        raw = article("Budget dispute delays the budget", "The budget is under review.")
        generated, = annotate_articles((raw,), limit_per_article=1)

        term, = generated.terms
        self.assertEqual(term.answer, "BUDGET")
        self.assertEqual(term.clue, "____ dispute delays the ____")
        self.assertEqual(term.evidence, "headline")

    def test_ignores_accent_fragments_numbers_and_stopwords(self):
        raw = article("Café and naïve", "The 2026 update is now live.")
        generated, = annotate_articles((raw,))

        self.assertEqual(generated.terms, ())

    def test_bounds_extracted_passage_length_around_the_answer(self):
        raw = article(
            "The update",
            "The western suburbs and the surrounding suburbs " * 4
            + "elected MARINER after the suburbs joined the regional council.",
        )
        generated, = annotate_articles((raw,), limit_per_article=10)
        term = next(term for term in generated.terms if term.answer == "MARINER")

        self.assertIn("elected ____ after", term.clue)
        self.assertLessEqual(len(term.clue), 150)
        self.assertTrue(_is_grounded(Candidate(term.answer, term.clue, term.evidence, generated)))
