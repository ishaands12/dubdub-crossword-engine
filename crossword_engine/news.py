"""Read a dated corpus with source-backed candidate annotations."""

import json
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from .domain import TOPICS, Article, Term


def _required_text(obj: dict, field: str) -> str:
    value = obj.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _parse_article(record: dict, news_date: str) -> Article:
    if not isinstance(record, dict):
        raise ValueError("Each article must be an object")
    title = _required_text(record, "title")
    url = _required_text(record, "url")
    address = urlsplit(url)
    if address.scheme not in {"http", "https"} or not address.netloc:
        raise ValueError(f"Article URL must be absolute HTTP or HTTPS: {url}")
    if _required_text(record, "published_date") != news_date:
        raise ValueError(f"Article date does not match the corpus date: {title}")
    topic = _required_text(record, "topic")
    if topic not in TOPICS:
        raise ValueError(f"Unknown article topic: {topic}")
    body = _required_text(record, "body")
    records = record.get("terms", [])
    if not isinstance(records, list):
        raise ValueError(f"Article terms must be an array: {title}")
    terms = []
    for term in records:
        if not isinstance(term, dict):
            raise ValueError(f"Each term must be an object: {title}")
        evidence = _required_text(term, "evidence")
        if evidence not in {"headline", "body"}:
            raise ValueError(f"Unknown evidence location: {evidence}")
        terms.append(Term(_required_text(term, "answer"), _required_text(term, "clue"), evidence))
    return Article(title, url, news_date, topic, body, tuple(terms))


def load_corpus(path: Path) -> tuple[Article, ...]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("News corpus must be an object")
    news_date = _required_text(document, "news_date")
    if date.fromisoformat(news_date).isoformat() != news_date:
        raise ValueError("news_date must use YYYY-MM-DD")
    records = document.get("articles")
    if not isinstance(records, list) or not records:
        raise ValueError("The corpus must contain at least one article")
    return tuple(_parse_article(record, news_date) for record in records)
