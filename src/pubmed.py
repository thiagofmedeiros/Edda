"""
pubmed.py -- PubMed E-utilities search tool.

Searches live PubMed for surgical literature and returns structured results
(PMID, title, authors, year, abstract) ready to inject into the agent context.

Free API, no key required for <= 3 req/s.
Rate limit: 10 req/s with a free API key from https://www.ncbi.nlm.nih.gov/account/
Set NCBI_API_KEY env variable to enable higher rate limits.
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "SurgicalAssistant"
EMAIL = "surgical-assistant@example.com"  # change to your email

# Surgical MeSH filters applied to every query to keep results relevant
# Single broad MeSH term -- less likely to over-filter than a compound expression
MESH_FILTER = 'cholecystectomy[MeSH]'

_last_call: float = 0.0


def _get(url: str, retries: int = 3) -> str:
    """Rate-limited HTTP GET with retry."""
    global _last_call
    api_key = os.environ.get("NCBI_API_KEY", "")
    if api_key:
        url += f"&api_key={api_key}"
    url += f"&tool={TOOL}&email={urllib.parse.quote(EMAIL)}"

    # Rate limit: 3 req/s without key, 10 req/s with key
    min_interval = 0.11 if api_key else 0.34
    elapsed = time.time() - _last_call
    if elapsed < min_interval:
        time.sleep(min_interval - elapsed)

    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                _last_call = time.time()
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.0)
    return ""


def _esearch(query: str, max_results: int = 5) -> list[str]:
    """Return list of PMIDs for query."""
    q = urllib.parse.quote(f"({query}) AND {MESH_FILTER}")
    url = (f"{BASE}/esearch.fcgi?db=pubmed&term={q}"
           f"&retmax={max_results}&sort=relevance&retmode=json")
    try:
        data = json.loads(_get(url))
        return data.get("esearchresult", {}).get("idlist", [])
    except Exception:
        # Fallback: no mesh filter
        q2 = urllib.parse.quote(query)
        url2 = f"{BASE}/esearch.fcgi?db=pubmed&term={q2}&retmax={max_results}&sort=relevance&retmode=json"
        try:
            data = json.loads(_get(url2))
            return data.get("esearchresult", {}).get("idlist", [])
        except Exception:
            return []


def _efetch(pmids: list[str]) -> list[dict]:
    """Fetch title, abstract, authors, year for given PMIDs."""
    if not pmids:
        return []
    ids = ",".join(pmids)
    url = f"{BASE}/efetch.fcgi?db=pubmed&id={ids}&retmode=xml&rettype=abstract"
    try:
        xml_text = _get(url)
    except Exception as e:
        return [{"error": str(e)}]

    results = []
    try:
        root = ET.fromstring(xml_text)
        for article in root.findall(".//PubmedArticle"):
            try:
                pmid = article.findtext(".//PMID", "")
                title = article.findtext(".//ArticleTitle", "")
                year = (article.findtext(".//PubDate/Year")
                        or article.findtext(".//PubDate/MedlineDate", "")[:4])
                # Authors
                authors = []
                for a in article.findall(".//Author")[:3]:
                    ln = a.findtext("LastName", "")
                    fn = a.findtext("ForeName", "")
                    if ln:
                        authors.append(f"{ln} {fn}".strip())
                # Abstract (may have multiple sections)
                abstract_parts = [t.text or "" for t in article.findall(".//AbstractText")]
                abstract = " ".join(abstract_parts).strip()
                # Clean HTML entities
                abstract = re.sub(r"<[^>]+>", "", abstract)
                abstract = abstract[:600]  # truncate for context budget

                results.append({
                    "pmid": pmid,
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "abstract": abstract,
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                })
            except Exception:
                continue
    except ET.ParseError:
        pass

    return results


def search_pubmed(query: str, max_results: int = 4) -> str:
    """
    Search PubMed for surgical literature relevant to query.
    Returns JSON string of results for injection into agent context.
    """
    try:
        pmids = _esearch(query, max_results=max_results)
        if not pmids:
            return json.dumps({"query": query, "results": [], "message": "No results found."})
        articles = _efetch(pmids)
        return json.dumps({
            "query": query,
            "results": articles,
            "count": len(articles),
        }, indent=2)
    except Exception as e:
        return json.dumps({"query": query, "error": str(e), "results": []})


# ---- Formatting for agent context ------------------------------------------

def format_pubmed_results(raw_json: str) -> str:
    """Format PubMed results as readable text for the agent reason prompt."""
    try:
        data = json.loads(raw_json)
    except Exception:
        return raw_json

    if not data.get("results"):
        return "PubMed: No relevant articles found."

    lines = [f"PubMed search: '{data.get('query', '')}' ({data.get('count', 0)} results)"]
    for i, art in enumerate(data["results"], 1):
        if "error" in art:
            continue
        authors = ", ".join(art.get("authors", []))
        year = art.get("year", "")
        title = art.get("title", "")
        pmid = art.get("pmid", "")
        abstract = art.get("abstract", "")[:300]
        lines.append(f"\n[PM{i}] {authors} ({year}). {title}. PMID:{pmid}")
        if abstract:
            lines.append(f"      {abstract}...")
    return "\n".join(lines)
