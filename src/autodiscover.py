"""
autodiscover.py -- Auto-discover local documents and extract metadata.

Scans DOCS_DIR for supported files, extracts name/description from:
  PDF  -- PDF metadata (Title, Subject, Author) + first-page text
  DOCX -- core properties (title, description) + first paragraph
  video-- filename + ffprobe metadata
  image-- filename + EXIF description if present
  txt/md/srt/vtt -- filename + first non-empty line

Returns list of source dicts ready to merge into SOURCES.
Already-known sources (matched by filename stem) are not duplicated.
"""
import re
import subprocess
from pathlib import Path

SUPPORTED_EXT = {
    ".pdf", ".docx", ".doc",
    ".html", ".htm", ".txt", ".md",
    ".srt", ".vtt",
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".mp3", ".m4a", ".wav",
    ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif",
}

TYPE_MAP = {
    ".pdf": "pdf", ".docx": "docx", ".doc": "docx",
    ".html": "html", ".htm": "html",
    ".txt": "txt", ".md": "md",
    ".srt": "transcript", ".vtt": "transcript",
    ".mp4": "video", ".mkv": "video", ".avi": "video",
    ".mov": "video", ".webm": "video", ".mp3": "video",
    ".m4a": "video", ".wav": "video",
    ".png": "image", ".jpg": "image", ".jpeg": "image",
    ".webp": "image", ".tiff": "image", ".tif": "image",
}


# ---- Slug helpers -----------------------------------------------------------

def _slug(path: Path) -> str:
    """Filesystem-safe id from filename."""
    stem = path.stem.lower()
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")[:40]


def _clean_str(s: str) -> str:
    if not s:
        return ""
    return " ".join(s.split())[:200]


# ---- Per-format metadata extractors ----------------------------------------

def _is_valid_title(s: str) -> bool:
    """Reject PDF metadata titles that are clearly garbage or internal names."""
    if not s or len(s) < 4:
        return False
    s_lower = s.lower()
    # Reject if looks like a filename/draft/encoded string
    bad_patterns = [
        r"^draft\s+\d",  # "Draft 5"
        r"^untitled",
        r"^unknown",
        r"^microsoft\s+word",
        r"^[a-z0-9+/]{20,}",  # base64-like garbage
        r"^[A-Za-z0-9+/\-]{6,},[A-Za-z0-9]",  # encoded IDs like "DAEcbEN-O8U,BAEG9gJGcRE"
        r"\.readable$",
        r"\.docx?$",
    ]
    for pat in bad_patterns:
        if re.search(pat, s, re.IGNORECASE):
            return False
    # Reject if too many non-alphabetic chars (encoded junk)
    alpha = sum(1 for c in s if c.isalpha())
    if alpha / max(len(s), 1) < 0.4:
        return False
    return True


def _meta_pdf(path: Path) -> tuple[str, str]:
    """Return (name, description) from PDF metadata + first-page text."""
    name = desc = ""

    # 1. pdfinfo metadata
    try:
        res = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True)
        for line in res.stdout.splitlines():
            k, _, v = line.partition(":")
            k, v = k.strip().lower(), v.strip()
            if k == "title" and _is_valid_title(v):
                name = _clean_str(v)
            elif k in ("subject", "keywords") and v and _is_valid_title(v):
                desc = _clean_str(v)
    except FileNotFoundError:
        pass  # pdfinfo not installed / not in PATH

    # 2. pypdf fallback for metadata
    if not name:
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            meta = reader.metadata or {}
            t = _clean_str(meta.get("/Title", "") or "")
            if _is_valid_title(t):
                name = t
            if not desc:
                s = _clean_str(meta.get("/Subject", "") or meta.get("/Keywords", "") or "")
                if _is_valid_title(s):
                    desc = s
        except Exception:
            pass

    # 3. First-page text as fallback name/desc
    first_page_text = _first_pdf_text(path)
    lines = [ln.strip() for ln in first_page_text.splitlines() if len(ln.strip()) > 8]
    if not name and lines:
        # Take first line that looks like a title (not a page number, URL, etc.)
        for ln in lines[:5]:
            if _is_valid_title(ln) and not re.match(r'^(page|http|doi|www)', ln, re.I):
                name = _clean_str(ln);
                break
    if not desc and len(lines) > 1:
        desc = _clean_str(" ".join(lines[1:6]))

    return name or re.sub(r"[-_]+", " ", path.stem).title(), desc


def _first_pdf_text(path: Path) -> str:
    try:
        res = subprocess.run(
            ["pdftotext", "-f", "1", "-l", "2", str(path), "-"],
            capture_output=True, text=True
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout
    except FileNotFoundError:
        pass
    try:
        from pdfminer.high_level import extract_text
        return extract_text(str(path), page_numbers=[0, 1])
    except Exception:
        pass
    try:
        from pypdf import PdfReader
        r = PdfReader(str(path))
        return " ".join((r.pages[i].extract_text() or "") for i in range(min(2, len(r.pages))))
    except Exception:
        return ""


def _meta_docx(path: Path) -> tuple[str, str]:
    name = desc = ""
    try:
        from docx import Document
        doc = Document(str(path))
        cp = doc.core_properties
        name = _clean_str(cp.title or "")
        desc = _clean_str(cp.description or cp.subject or "")
        if not name:
            # Use first heading or first non-empty paragraph
            for para in doc.paragraphs:
                t = para.text.strip()
                if not t:
                    continue
                if para.style and "heading" in para.style.name.lower():
                    name = _clean_str(t);
                    break
                if not name:
                    name = _clean_str(t)
                else:
                    desc = desc or _clean_str(t)
                    break
    except Exception:
        pass
    return name or path.stem, desc


def _meta_video(path: Path) -> tuple[str, str]:
    name = desc = ""
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", str(path)],
            capture_output=True, text=True
        )
        import json
        data = json.loads(res.stdout)
        tags = data.get("format", {}).get("tags", {})
        name = _clean_str(tags.get("title", "") or tags.get("Title", ""))
        desc = _clean_str(
            tags.get("comment", "") or tags.get("description", "") or
            tags.get("artist", "") or tags.get("album", "")
        )
        if not desc:
            dur = float(data.get("format", {}).get("duration", 0))
            if dur:
                desc = f"Duration: {int(dur // 60)}m {int(dur % 60)}s"
    except Exception:
        pass
    return name or path.stem, desc


def _meta_text(path: Path) -> tuple[str, str]:
    try:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
                 if ln.strip() and not ln.strip().startswith(("-->", "WEBVTT"))]
        # Strip SRT sequence numbers
        lines = [ln for ln in lines if not re.match(r"^\d+$", ln)]
        lines = [re.sub(r"^\d{2}:\d{2}.*-->.*", "", ln) for ln in lines]
        lines = [ln.strip() for ln in lines if ln.strip()]
        name = re.sub(r'^#+\s*', '', _clean_str(lines[0])) if lines else path.stem
        desc = _clean_str(" ".join(lines[1:4])) if len(lines) > 1 else ""
        return name, desc
    except Exception:
        return path.stem, ""


def _meta_image(path: Path) -> tuple[str, str]:
    desc = ""
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS
        img = Image.open(str(path))
        exif = img._getexif() or {}
        for tag_id, val in exif.items():
            tag = TAGS.get(tag_id, "")
            if tag in ("ImageDescription", "UserComment") and val:
                desc = _clean_str(str(val));
                break
    except Exception:
        pass
    return path.stem, desc


# ---- Main discovery function ------------------------------------------------

def discover_docs(docs_dir: Path, known_ids: set[str] | None = None) -> list[dict]:
    """
    Scan docs_dir, return list of source dicts for each supported file.
    Skips files whose slug is already in known_ids.
    """
    if not docs_dir.exists():
        return []

    known_ids = known_ids or set()
    sources = []

    _used_slugs: set[str] = set(known_ids)
    for path in sorted(docs_dir.iterdir()):
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXT:
            continue
        # Skip hidden files and temp files
        if path.name.startswith((".", "_")):
            continue

        slug = _slug(path)
        # Skip if already known (configured manually or duplicate)
        if slug in known_ids:
            continue
        # Handle slug collision within discovered set
        base_slug = slug;
        i = 2
        while slug in _used_slugs:
            slug = f"{base_slug}_{i}";
            i += 1
        _used_slugs.add(slug)

        kind = TYPE_MAP.get(ext, "txt")

        # Extract metadata
        try:
            if kind == "pdf":
                name, desc = _meta_pdf(path)
            elif kind == "docx":
                name, desc = _meta_docx(path)
            elif kind == "video":
                name, desc = _meta_video(path)
            elif kind == "image":
                name, desc = _meta_image(path)
            else:
                name, desc = _meta_text(path)
        except Exception as e:
            name, desc = path.stem, f"[metadata extraction failed: {e}]"

        # Fallback: clean up filename as name
        if not name or name == path.stem:
            name = re.sub(r"[-_]+", " ", path.stem).title()

        src = {
            "id": slug,
            "name": name,
            "path": str(path),
            "type": kind,
        }
        if desc:
            src["description"] = desc

        sources.append(src)
        print(f"  [autodiscover] {kind:10s} {path.name}")
        print(f"                 name: {name}")
        if desc:
            print(f"                 desc: {desc[:80]}")

    return sources
