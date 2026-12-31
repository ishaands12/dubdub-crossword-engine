"""Ingest public article pages from dated Guardian archives or RSS and Atom feeds."""

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from email.utils import parsedate_to_datetime
from functools import lru_cache
from html.parser import HTMLParser
from ipaddress import ip_address
from json import JSONDecodeError, loads
import os
from pathlib import Path
import re
import ssl
import sys
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

from .domain import TOPICS, Article, Topic

GUARDIAN = "https://www.theguardian.com"
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
DEFAULT_SECTIONS: dict[str, Topic] = {
    "sport": "sports",
    "film": "entertainment",
    "music": "entertainment",
    "politics": "current_affairs",
    "business": "current_affairs",
    "technology": "current_affairs",
    "world": "other",
}
_MAX_BYTES = 4_000_000
_TIMEOUT_SECONDS = 12
_WORKERS = 3
_MAX_SOURCES = 12
_MAX_PER_SECTION = 16
_VOID = frozenset("area base br col embed hr img input link meta param source track wbr".split())
_SKIP = frozenset(("aside", "figure", "footer", "form", "header", "nav", "script", "style"))
Fetch = Callable[[str], str]


def _web_url(url: str) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname
    if parsed.scheme not in {"https", "http"} or not host or parsed.username or parsed.password:
        raise ValueError(f"Expected a public HTTP(S) URL: {url!r}")
    try:
        address = ip_address(host)
    except ValueError:
        if "." not in host or host.endswith((".local", ".localhost")):
            raise ValueError(f"Expected a public host: {host!r}") from None
    else:
        if not address.is_global:
            raise ValueError(f"Expected a public host: {host!r}")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path or "/", parsed.query, ""))


class _WebRedirects(HTTPRedirectHandler):
    max_redirections = 4

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, _web_url(newurl))


@lru_cache(maxsize=1)
def _ssl_context() -> ssl.SSLContext | None:
    if sys.platform == "darwin" and not {"SSL_CERT_FILE", "SSL_CERT_DIR"} & os.environ.keys():
        paths = ssl.get_default_verify_paths()
        system_bundle = Path("/etc/ssl/cert.pem")
        if paths.cafile is None and paths.capath is None and system_bundle.is_file():
            return ssl.create_default_context(cafile=str(system_bundle))
    return None


def _fetch(url: str) -> str:
    request = Request(_web_url(url), headers={"User-Agent": "DubdubCrossword/0.1"})
    opener = build_opener(_WebRedirects(), HTTPSHandler(context=_ssl_context()))
    with opener.open(request, timeout=_TIMEOUT_SECONDS) as response:
        if response.headers.get_content_type() not in {"text/html", "text/xml", "application/xml",
                                                       "application/rss+xml", "application/atom+xml",
                                                       "application/xhtml+xml"}:
            raise ValueError(f"Expected an HTML or XML response from {url}")
        raw = response.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError(f"Response exceeded {_MAX_BYTES} bytes from {url}")
        return raw.decode(response.headers.get_content_charset() or "utf-8", errors="replace")


def _optional_url(value: str, base: str) -> str | None:
    if not value.strip():
        return None
    try:
        return _web_url(urljoin(base, value))
    except ValueError:
        return None


def _publication_day(value: str, publication_zone: tzinfo) -> date | None:
    try:
        timestamp = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        try:
            timestamp = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
    # A timestamp without an offset cannot be placed in the publication window.
    if timestamp.tzinfo is None:
        return None
    return timestamp.astimezone(publication_zone).date()


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)


def _guardian_links(html: str, base: str, path_date: str) -> list[tuple[str, str]]:
    parser = _Links()
    parser.feed(html)
    articles = {}
    pattern = rf"/[a-z0-9-]+/{path_date}/[a-z0-9-]+/?"
    for href in parser.hrefs:
        url = _optional_url(href, base)
        if url is None:
            continue
        parsed = urlsplit(url)
        if parsed.hostname not in {"theguardian.com", "www.theguardian.com"}:
            continue
        if re.fullmatch(pattern, parsed.path) and parsed.path.rstrip("/").rsplit("/", 1)[-1] != "all":
            articles[f"{GUARDIAN}{parsed.path.rstrip('/')}"] = ""
    return list(articles.items())


def _feed_links(xml: str, base: str, day: date, publication_zone: tzinfo) -> list[tuple[str, str]]:
    # Feeds do not need declarations or XML entities beyond predefined XML escapes.
    if "<!DOCTYPE" in xml.upper():
        raise ValueError("Feed contains a document type declaration")
    root = ElementTree.fromstring(xml)
    articles = {}
    for item in root.iter():
        if item.tag.rsplit("}", 1)[-1] not in {"item", "entry"}:
            continue
        published = ""
        url = None
        for node in item:
            kind = node.tag.rsplit("}", 1)[-1]
            if kind in {"pubDate", "published", "date"} and node.text:
                published = node.text
            if kind == "link" and node.attrib.get("rel", "alternate") == "alternate":
                url = _optional_url(node.attrib.get("href") or node.text or "", base) or url
        if url and (not published or _publication_day(published, publication_zone) in {None, day}):
            articles[url] = published
    return list(articles.items())


@dataclass(frozen=True)
class _Frame:
    tag: str
    scope: int
    skip: bool
    capture: list[str] | None = None


class _ArticleMarkup(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.meta: dict[str, str] = {}
        self.canonical = ""
        self.schemas: list[str] = []
        self.headings: list[str] = []
        self.paragraphs: dict[int, list[str]] = {1: [], 2: []}
        self.stack: list[_Frame] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        fields = {key: value or "" for key, value in attrs}
        if tag == "meta":
            name = fields.get("property") or fields.get("name") or fields.get("itemprop")
            if name and fields.get("content"):
                self.meta.setdefault(name.lower(), fields["content"])
        if tag == "link" and fields.get("rel", "").lower() == "canonical":
            self.canonical = fields.get("href", "")
        if tag == "time" and "datepublished" in fields.get("itemprop", "").lower().split():
            self.meta.setdefault("datepublished", fields.get("datetime", ""))
        if tag in _VOID:
            return

        parent = self.stack[-1] if self.stack else _Frame("", 0, False)
        scope = parent.scope or int(tag == "article")
        class_names = {name.lower() for name in fields.get("class", "").split()}
        selector = fields.get("id", "").lower()
        if (
            "articlebody" in fields.get("itemprop", "").lower().split()
            or selector in {"article-body", "articlebody"}
            or class_names & {"article-body", "article__body", "article-body-viewer-selector"}
        ):
            scope = 2
        skip = parent.skip or tag in _SKIP or fields.get("role") in {"complementary", "navigation"}
        capture = None
        if (
            (tag == "script" and fields.get("type", "").lower() == "application/ld+json")
            or tag == "h1"
            or (tag == "p" and scope and not skip)
        ):
            capture = []
        self.stack.append(_Frame(tag, scope, skip, capture))

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index].tag != tag:
                continue
            frame = self.stack[index]
            del self.stack[index:]
            if frame.capture is not None:
                content = "".join(frame.capture)
                if tag == "script":
                    self.schemas.append(content)
                elif tag == "h1":
                    self.headings.append(_clean(content))
                else:
                    self.paragraphs[frame.scope].append(_clean(content))
            return

    def handle_data(self, data: str) -> None:
        if any(frame.tag in {"script", "style"} for frame in self.stack):
            if self.stack[-1].tag == "script" and self.stack[-1].capture is not None:
                self.stack[-1].capture.append(data)
            return
        for frame in reversed(self.stack):
            if frame.capture is not None:
                frame.capture.append(data)
                return


def _clean(text: str) -> str:
    return " ".join(text.split())


def _objects(value):
    if isinstance(value, list):
        for child in value:
            yield from _objects(child)
    elif isinstance(value, dict):
        yield value
        yield from _objects(value.get("@graph"))


def _schema_article(scripts: list[str]) -> dict:
    for script in scripts:
        try:
            payload = loads(script)
        except (JSONDecodeError, RecursionError):
            continue
        for item in _objects(payload):
            types = item.get("@type", [])
            if isinstance(types, str):
                types = [types]
            if isinstance(types, list) and any(
                isinstance(article_type, str) and article_type.endswith(("Article", "BlogPosting"))
                for article_type in types
            ):
                return item
    return {}


def _extract_article(
    html: str, url: str, topic: Topic, day: date, feed_date: str, publication_zone: tzinfo,
) -> Article | None:
    parser = _ArticleMarkup()
    parser.feed(html)
    schema = _schema_article(parser.schemas)
    access = parser.meta.get("article:content_tier", "").lower()
    if schema.get("isAccessibleForFree") in (False, "false") or access in {"paid", "locked", "subscriber"}:
        return None

    published = (
        parser.meta.get("article:published_time")
        or schema.get("datePublished")
        or parser.meta.get("datepublished")
        or parser.meta.get("pubdate")
        or feed_date
    )
    if not isinstance(published, str) or _publication_day(published, publication_zone) != day:
        return None

    title = parser.meta.get("og:title") or schema.get("headline") or next(iter(parser.headings), "")
    if not isinstance(title, str) or not _clean(title):
        return None
    canonical = _optional_url(parser.canonical or parser.meta.get("og:url", ""), url) or url
    if urlsplit(canonical).hostname.removeprefix("www.") != urlsplit(url).hostname.removeprefix("www."):
        canonical = url
    parsed_url = urlsplit(canonical)
    query = "&".join(
        field for field in parsed_url.query.split("&")
        if field and not field.lower().startswith(("utm_", "fbclid=", "gclid="))
    )
    canonical = urlunsplit((parsed_url.scheme, parsed_url.netloc, parsed_url.path, query, ""))

    body = "\n\n".join(filter(None, parser.paragraphs[2]))
    if not body and isinstance(schema.get("articleBody"), str):
        body = schema["articleBody"].strip()
    if not body:
        paragraphs = list(filter(None, parser.paragraphs[1]))
        if len(paragraphs) >= 2:
            body = "\n\n".join(paragraphs)
    if len(body.split()) < 35:
        return None
    return Article(_clean(title), canonical, day.isoformat(), topic, body, ())


def _archive_dates(day: date, publication_zone: tzinfo) -> tuple[date, ...]:
    if publication_zone is timezone.utc:
        return (day,)
    # Guardian archive pages use London dates even when evaluating another zone.
    london = ZoneInfo("Europe/London")
    start = datetime.combine(day, time.min, publication_zone).astimezone(timezone.utc)
    end = datetime.combine(day + timedelta(days=1), time.min, publication_zone).astimezone(timezone.utc)
    first = start.astimezone(london).date()
    last = (end - timedelta(microseconds=1)).astimezone(london).date()
    return tuple(last - timedelta(days=offset) for offset in range((last - first).days + 1))


def ingest_day(
    day: date,
    *,
    sections: Mapping[str, Topic] | None = None,
    feeds: Mapping[str, Topic] | None = None,
    max_per_section: int = 8,
    publication_zone: tzinfo = timezone.utc,
    fetch: Fetch = _fetch,
) -> tuple[Article, ...]:
    """Fetch full-text articles first published on the requested calendar day.

    Section keys name Guardian archive sections. Feed keys are RSS or Atom URLs.
    Providing only feeds uses those feeds exclusively. To combine sources,
    supply both mappings. Seed dates can be replayed without fixture data.
    """
    if type(day) is not date:
        raise ValueError("day must be a date representing a publication day")
    if type(max_per_section) is not int or not 1 <= max_per_section <= _MAX_PER_SECTION:
        raise ValueError(f"max_per_section must be between 1 and {_MAX_PER_SECTION}")
    if sections is None and feeds is None:
        sections = DEFAULT_SECTIONS
    path_dates = tuple(
        f"{archive_day.year}/{_MONTHS[archive_day.month - 1]}/{archive_day.day:02d}"
        for archive_day in _archive_dates(day, publication_zone)
    )
    sources: list[tuple[tuple[tuple[str, str | None], ...], Topic]] = []
    for section, topic in (sections or {}).items():
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", section):
            raise ValueError(f"Invalid Guardian section: {section!r}")
        sources.append((tuple(
            (f"{GUARDIAN}/{section}/{path_date}/all", path_date) for path_date in path_dates
        ), topic))
    for url, topic in (feeds or {}).items():
        sources.append((((_web_url(url), None),), topic))
    if not sources or len(sources) > _MAX_SOURCES:
        raise ValueError(f"Configure between 1 and {_MAX_SOURCES} news sources")
    for _, topic in sources:
        if topic not in TOPICS:
            raise ValueError(f"Unknown news topic: {topic!r}")

    errors = []
    found: dict[str, Article] = {}
    downloaded: dict[str, Article | None] = {}

    def fetch_item(item: tuple[str, str, Topic]) -> tuple[str, Article | None, str | None]:
        url, feed_date, topic = item
        try:
            return url, _extract_article(fetch(url), url, topic, day, feed_date, publication_zone), None
        except (OSError, ValueError, RecursionError) as error:
            return url, None, str(error)

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        for locations, topic in sources:
            accepted = 0
            for source, path_date in locations:
                try:
                    page = fetch(source)
                    links = (
                        _feed_links(page, source, day, publication_zone)
                        if path_date is None else _guardian_links(page, source, path_date)
                    )
                except (OSError, ValueError, ElementTree.ParseError) as error:
                    errors.append(f"{source}: {error}")
                    continue

                budget = max_per_section + max(2, max_per_section // 2)
                for start in range(0, min(budget, len(links)), _WORKERS):
                    batch = links[start:min(start + _WORKERS, budget)]
                    pending = [(url, feed_date, topic) for url, feed_date in batch if url not in downloaded]
                    for url, article, problem in pool.map(fetch_item, pending):
                        downloaded[url] = article
                        if problem is not None:
                            errors.append(f"{url}: {problem}")
                    for url, _ in batch:
                        article = downloaded[url]
                        if article and article.url not in found:
                            found[article.url] = article
                            accepted += 1
                            if accepted == max_per_section:
                                break
                    if accepted == max_per_section:
                        break
                if accepted == max_per_section:
                    break

    if not found:
        details = f" Fetch errors include {errors[0]}" if errors else ""
        raise ValueError(f"No public full-text articles found for {day} ({publication_zone}).{details}")
    return tuple(found.values())
