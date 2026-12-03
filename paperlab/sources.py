"""새 논문 수집: arXiv(API), NBER(목록 API), SSRN(Crossref에 등록된 DOI 10.2139).

SSRN은 공식 API가 없고 사이트가 자동 수집을 막아서, Crossref가 받은 SSRN 등록 정보(제목·초록)를 읽는다.
모든 기록은 같은 모양으로 맞춘다: id, source, title, authors, abstract, published, url, pdf_url.
"""

from __future__ import annotations

import html
import re
import time
from datetime import date, datetime

import requests

from . import config

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def _clean(text) -> str:
    if isinstance(text, list):
        text = " ".join(map(str, text))
    return _WS.sub(" ", html.unescape(_TAG.sub(" ", html.unescape(str(text or ""))))).strip()


def _get(url: str, params: dict | None = None, tries: int = 3) -> requests.Response:
    last = None
    for attempt in range(tries):
        try:
            resp = requests.get(url, params=params, headers={"User-Agent": config.USER_AGENT}, timeout=60)
            if resp.status_code == 200:
                return resp
            last = RuntimeError(f"{url} -> HTTP {resp.status_code}")
        except requests.RequestException as exc:
            last = exc
        time.sleep(3 * (attempt + 1))
    raise last


def fetch_arxiv(since: date, page: int = 100, max_pages: int = 30) -> list[dict]:
    import feedparser

    query = " OR ".join(f"cat:{c}" for c in config.ARXIV_CATEGORIES)
    out: list[dict] = []
    for i in range(max_pages):
        resp = _get("http://export.arxiv.org/api/query", {
            "search_query": query, "sortBy": "submittedDate", "sortOrder": "descending",
            "start": i * page, "max_results": page})
        entries = feedparser.parse(resp.text).entries
        if not entries:
            break
        older = False
        for e in entries:
            published = e.published[:10]
            if published < since.isoformat():
                older = True
                continue
            arxiv_id = e.id.rsplit("/abs/", 1)[-1]
            base = re.sub(r"v\d+$", "", arxiv_id)
            out.append({
                "id": f"arxiv:{base}", "source": "arxiv", "title": _clean(e.title),
                "authors": [a.get("name", "") for a in e.get("authors", [])],
                "abstract": _clean(e.summary), "published": published,
                "url": f"https://arxiv.org/abs/{base}", "pdf_url": f"https://arxiv.org/pdf/{base}",
                "categories": [t["term"] for t in e.get("tags", [])],
            })
        if older:
            break
        time.sleep(3)   # arXiv 권고 간격
    return out


def fetch_nber(since: date, per_page: int = 100, max_pages: int = 4) -> list[dict]:
    """NBER는 날짜가 '월 연도'로만 나온다. 그 달의 1일로 적고 since의 달 이후만 받는다."""
    out: list[dict] = []
    floor = since.replace(day=1)
    for page in range(1, max_pages + 1):
        resp = _get("https://www.nber.org/api/v1/working_page_listing/contentType/working_paper/_/_/search",
                    {"page": page, "perPage": per_page, "sortBy": "public_date"})
        rows = resp.json().get("results", [])
        if not rows:
            break
        older = False
        for row in rows:
            try:
                month = datetime.strptime(row.get("displaydate", ""), "%B %Y").date()
            except ValueError:
                continue
            if month < floor:
                older = True
                continue
            number = row.get("url", "").rsplit("/", 1)[-1]
            out.append({
                "id": f"nber:{number}", "source": "nber", "title": _clean(row.get("title")),
                "authors": [_clean(a) for a in row.get("authors", [])],
                "abstract": _clean(row.get("abstract")), "published": month.isoformat(),
                "url": f"https://www.nber.org{row.get('url', '')}",
                "pdf_url": f"https://www.nber.org/system/files/working_papers/{number}/{number}.pdf",
            })
        if older:
            break
        time.sleep(1)
    return out


def fetch_ssrn(since: date, rows: int = 100) -> list[dict]:
    seen: dict[str, dict] = {}
    for query in config.SSRN_QUERIES:
        resp = _get("https://api.crossref.org/works", {
            "filter": f"prefix:10.2139,from-created-date:{since.isoformat()}",
            "query.bibliographic": query, "rows": rows,
            "select": "DOI,title,abstract,created,author,URL"})
        for item in resp.json()["message"]["items"]:
            doi = item.get("DOI", "")
            if not doi or doi in seen:
                continue
            authors = [" ".join(filter(None, [a.get("given"), a.get("family")])) for a in item.get("author", [])]
            number = doi.rsplit(".", 1)[-1]
            seen[doi] = {
                "id": f"ssrn:{number}", "source": "ssrn", "title": _clean(item.get("title")),
                "authors": authors, "abstract": _clean(item.get("abstract")),
                "published": item.get("created", {}).get("date-time", "")[:10],
                "url": f"https://papers.ssrn.com/abstract={number}", "pdf_url": "", "doi": doi,
            }
        time.sleep(1)
    return list(seen.values())


FETCHERS = {"arxiv": fetch_arxiv, "nber": fetch_nber, "ssrn": fetch_ssrn}
