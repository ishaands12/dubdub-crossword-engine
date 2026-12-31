import unittest
from datetime import date
from zoneinfo import ZoneInfo

from crossword_engine.ingest import ingest_day

DAY = date(2025, 1, 20)
GUARDIAN = "https://www.theguardian.com"
STORY_BODY = " ".join(["The reporters described the details and interviewed several witnesses."] * 6)


def story(timestamp, *, canonical="", extra=""):
    return (
        '<meta property="og:title" content="Report from the city">'
        f'<meta property="article:published_time" content="{timestamp}">'
        f'<link rel="canonical" href="{canonical}">'
        '<article><header><p>Deck excluded from the text.</p></header>'
        '<div class="article-body-viewer-selector">'
        f"<p>{STORY_BODY}</p>"
        "<figure><p>Related story teaser.</p></figure>"
        f"{extra}</div></article>"
    )


class IngestTests(unittest.TestCase):
    def test_guardian_uses_article_date_and_deduplicates_across_sections(self):
        article = f"{GUARDIAN}/football/2025/jan/20/a-report"
        next_utc_day = f"{GUARDIAN}/business/2025/jan/20/late-report"
        documents = {
            f"{GUARDIAN}/sport/2025/jan/20/all": (
                f'<a href="{article}?CMP=foo">Report</a><a href="{article}">Duplicate</a>'
            ),
            f"{GUARDIAN}/business/2025/jan/20/all": (
                f'<a href="{article}">Crosslisted</a><a href="{next_utc_day}">Another report</a>'
            ),
            article: story("2025-01-21T00:45:00+01:00"),
            next_utc_day: story("2025-01-20T23:30:00-03:00"),
        }

        articles = ingest_day(DAY, sections={"sport": "sports", "business": "current_affairs"}, fetch=documents.__getitem__)

        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0].url, article)
        self.assertEqual(articles[0].published_date, DAY.isoformat())
        self.assertEqual(articles[0].topic, "sports")
        self.assertEqual(articles[0].body, STORY_BODY)
        self.assertEqual(articles[0].terms, ())

    def test_guardian_uses_both_london_archives_for_an_ist_publication_day(self):
        previous_london = f"{GUARDIAN}/football/2025/jan/19/previous-london"
        requested_london = f"{GUARDIAN}/football/2025/jan/20/requested-london"
        next_ist_day = f"{GUARDIAN}/football/2025/jan/20/next-ist-day"
        documents = {
            f"{GUARDIAN}/sport/2025/jan/19/all": f'<a href="{previous_london}">Late on January 19</a>',
            f"{GUARDIAN}/sport/2025/jan/20/all": (
                f'<a href="{requested_london}">Early on January 20</a>'
                f'<a href="{next_ist_day}">Late on January 20</a>'
            ),
            previous_london: story("2025-01-19T18:31:00Z"),
            requested_london: story("2025-01-20T18:29:00Z"),
            next_ist_day: story("2025-01-20T18:31:00Z"),
        }

        articles = ingest_day(
            DAY,
            sections={"sport": "sports"},
            fetch=documents.__getitem__,
            publication_zone=ZoneInfo("Asia/Kolkata"),
        )

        self.assertCountEqual([article.url for article in articles], [previous_london, requested_london])
        self.assertTrue(all(article.published_date == DAY.isoformat() for article in articles))

    def test_rss_fetches_article_and_rejects_feed_summaries_for_missing_body(self):
        feed = "https://publisher.example/rss"
        full = "https://publisher.example/news?id=99"
        excerpt = "https://publisher.example/news?id=42"
        documents = {
            feed: f"""
                <rss version="2.0"><channel>
                  <item><link>{full}</link><pubDate>Mon, 20 Jan 2025 12:00:00 GMT</pubDate></item>
                  <item><link>{excerpt}</link><description>{STORY_BODY}</description></item>
                </channel></rss>
            """,
            full: story("2025-01-20T11:55:00Z", canonical=full),
            excerpt: '<meta property="article:published_time" content="2025-01-20T11:00:00Z"><h1>Excerpt</h1>',
        }

        articles = ingest_day(DAY, feeds={feed: "entertainment"}, fetch=documents.__getitem__)

        self.assertEqual([article.url for article in articles], [full])
        self.assertEqual(articles[0].title, "Report from the city")
        self.assertEqual(articles[0].body, STORY_BODY)

    def test_atom_does_not_extract_a_subscriber_only_article(self):
        feed = "https://publisher.example/atom"
        url = "https://publisher.example/premium"
        documents = {
            feed: f"""
                <feed xmlns="http://www.w3.org/2005/Atom">
                  <entry><link href="{url}"/><published>2025-01-20T13:05:00Z</published></entry>
                </feed>
            """,
            url: (
                '<script type="application/ld+json">'
                '{"@type":"NewsArticle","isAccessibleForFree":false}'
                '</script>' + story("2025-01-20T13:05:00Z")
            ),
        }

        with self.assertRaisesRegex(ValueError, "No public full-text articles found"):
            ingest_day(DAY, feeds={feed: "other"}, fetch=documents.__getitem__)
