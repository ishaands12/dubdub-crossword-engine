"""Create offline fill-in-the-blank clues from the words of an article."""

import re
from collections import Counter
from dataclasses import replace
from itertools import zip_longest

from .domain import Article, Evidence, Term

_WORD = re.compile(r"\b[A-Za-z]+\b")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
_STOPWORDS = frozenset(
    """
    ABOUT ABOVE ACROSS AFTER AGAIN AGAINST ALONG ALREADY ALSO AMONG AND ANOTHER ANY
    AROUND ASKED BACK BECAME BECAUSE BECOME BEEN BEFORE BEGAN BEHIND BEING BELOW BUT
    BOTH CAME CAN COULD DID DOES DOWN DURING EACH ELSE END ENDED EVEN EVERY FEW FIRST
    FOLLOWING FOR FORMER FOUND FROM FURTHER GET GETS GIVE GIVEN GOING GOOD HAD HAS HAVE
    HERE HIGHER HIM HIS HOW INTO ITS JUST KEEP KNOW LAST LATER LATEST LEAST LESS LET
    LIKE LIVE LONGER MADE MAKE MAKES MANY MAY MIGHT MORE MOST MUCH MUST NEAR NEED
    NEVER NEW NEWS NEXT NOT NOW OFF OFTEN ONCE ONE ONLY OTHER OUR OUT OVER OWN PART
    PER PLEASE PUT REALLY READ RELATED REPORT SAID SAME SAY SAYS SECOND SEE SEEN SHE
    SHOULD SINCE SOME STILL SUCH TAKE TAKES THAN THAT THE THEIR THEM THEN THERE THESE
    THEY THING THIS THOSE THOUGH THREE THROUGH TODAY TOGETHER TOO TOOK TOWARD TWO UNDER
    UNTIL UPDATE UPDATES UPON USE USED USING VERY VIA WANT WAS WATCH WAY WELL WERE
    WHAT WHEN WHERE WHETHER WHICH WHILE WHO WHOLE WHY WILL WITH WITHIN WITHOUT WOULD
    YEAR YEARS YET YOU YOUR
    """.split()
)
_MAX_CLUE_LENGTH = 150


def _tokens(text: str) -> list[str]:
    return [match.group().upper() for match in _WORD.finditer(text)]


def _masked_clue(passage: str, answer: str) -> str | None:
    pattern = re.compile(rf"\b(?ai:{answer})\b")
    target = pattern.search(passage)
    if target is None:
        return None
    if len(passage) > _MAX_CLUE_LENGTH:
        start = max(0, target.start() - 55)
        end = min(len(passage), start + _MAX_CLUE_LENGTH - 4)
        if start and not passage[start - 1].isspace():
            first_space = passage.find(" ", start, target.start())
            start = first_space + 1 if first_space >= 0 else target.start()
        if end < len(passage) and not passage[end].isspace():
            last_space = passage.rfind(" ", target.end(), end)
            end = last_space if last_space >= 0 else target.end()
        passage = ("…" if start else "") + passage[start:end].strip() + ("…" if end < len(passage) else "")
    clue = pattern.sub("____", passage)
    if len(clue) > _MAX_CLUE_LENGTH:
        clue = pattern.sub("___", passage)
    visible = re.findall(r"[A-Za-z]+", clue.upper())
    # The creator also rejects answers made by joining adjacent visible tokens.
    for start in range(len(visible)):
        joined = ""
        for token in visible[start:start + len(answer)]:
            joined += token
            if joined == answer:
                return None
            if not answer.startswith(joined):
                break
    if sum(word not in _STOPWORDS and len(word) >= 3 for word in visible) < 1:
        return None
    return clue


def _ranked_terms(
    passages: list[str],
    evidence: Evidence,
    headline_words: set[str],
    body_frequency: Counter[str],
) -> list[Term]:
    best: dict[str, tuple[tuple[int, int, int, str], Term]] = {}
    for index, passage in enumerate(passages):
        for answer in dict.fromkeys(_tokens(passage)):
            if not 3 <= len(answer) <= 9 or answer in _STOPWORDS:
                continue
            if evidence == "body" and answer in headline_words:
                continue
            clue = _masked_clue(passage, answer)
            if clue is None:
                continue
            rank = (-min(3, body_frequency[answer]), abs(len(answer) - 6), index, answer)
            if answer not in best or rank < best[answer][0]:
                best[answer] = rank, Term(answer=answer, clue=clue, evidence=evidence)
    return [term for _, term in sorted(best.values(), key=lambda item: item[0])]


def annotate_articles(
    articles: tuple[Article, ...],
    *,
    limit_per_article: int = 4,
) -> tuple[Article, ...]:
    """Keep curated terms and fill missing ones with masked headline and body text."""
    if limit_per_article < 1:
        raise ValueError("limit_per_article must be positive")
    annotated = []
    for article in articles:
        if article.terms:
            annotated.append(article)
            continue
        title = " ".join(article.title.split())
        body_passages = [" ".join(part.split()) for part in _SENTENCE_BREAK.split(article.body)[:8]]
        headline_words = set(_tokens(title))
        frequency = Counter(word for passage in body_passages for word in _tokens(passage))
        headlines = _ranked_terms([title], "headline", headline_words, frequency)
        bodies = _ranked_terms(body_passages, "body", headline_words, frequency)
        terms = [
            term
            for pair in zip_longest(headlines, bodies)
            for term in pair
            if term is not None
        ]
        annotated.append(replace(article, terms=tuple(terms[:limit_per_article])))
    return tuple(annotated)
