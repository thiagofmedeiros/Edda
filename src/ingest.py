"""
ingest.py -- Multi-modal, structure-aware document ingestion pipeline.

Supported source types (auto-detected from extension, or set "type" explicitly):
  html        -- remote or local HTML file
  pdf         -- remote or local PDF (text + per-page images for VLM)
  docx        -- local Word document (paragraphs, headings, tables, embedded images)
  txt / md    -- plain text or markdown
  transcript  -- video/audio transcript (.srt, .vtt, .txt)
  image       -- standalone image file (.png, .jpg, .jpeg, .webp, .tiff)

Chunk types produced:
  text_section  -- heading-bounded section with breadcrumb prefix
  figure        -- image + caption, VLM-described if not skipped
  table         -- table rows with heading context
  transcript    -- timestamped transcript segment
  proposition   -- atomic factual claim (post-processing pass)

Usage:
  python src/ingest.py                   # full pipeline
  python src/ingest.py --force           # re-process even if chunks.json exists
  python src/ingest.py --skip-vlm        # skip LLaVA image description
  python src/ingest.py --skip-props      # skip proposition decomposition
  python src/ingest.py --list            # list configured sources and exit
"""
from __future__ import annotations
import argparse, base64, json, re, subprocess, sys, time, urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    SOURCES, CHUNKS_FILE, DATA_DIR, DOCS_DIR, BASE_DIR,
    SECTION_CHUNK_OVERLAP_WORDS, MIN_CHUNK_WORDS, MAX_FIGURE_CAPTION_WORDS,
    MAX_TOKENS_VLM, MAX_TOKENS_PROPOSE, TEMPERATURE_PROPOSE,
)


# ---- Utilities --------------------------------------------------------------

def _require(pkg, install=None):
    try:
        return __import__(pkg)
    except ImportError:
        sys.exit(f"Missing: pip install {install or pkg.replace('_', '-')}")


def _clean(text):
    lines = [ln.strip() for ln in text.splitlines()
             if len(ln.strip()) >= 4 and not re.match(r"^[\W\d]{1,5}$", ln.strip())]
    return re.sub(r" {3,}", "  ", re.sub(r"\n{3,}", "\n\n", "\n".join(lines))).strip()


def _img_to_b64(data): return base64.b64encode(data).decode()


def _file_to_b64(path): return base64.b64encode(Path(path).read_bytes()).decode()


def _resolve_path(src):
    raw = src.get("path")
    if not raw: return None
    p = Path(raw)
    # Try as-is first (handles absolute paths and already-resolved autodiscover paths)
    if p.exists(): return p.resolve()
    # Try relative to DOCS_DIR then BASE_DIR
    for base in (DOCS_DIR, BASE_DIR):
        c = (base / p).resolve()
        if c.exists(): return c
    # Last resort: return resolved even if not found (will fail with clear error)
    return p.resolve()


def _detect_type(src):
    if "type" in src: return src["type"].lower()
    path = src.get("path", "")
    if path:
        ext = Path(path).suffix.lower().lstrip(".")
        m = {"pdf": "pdf", "docx": "docx", "doc": "docx", "html": "html", "htm": "html",
             "txt": "txt", "md": "md", "srt": "transcript", "vtt": "transcript",
             "mp4": "video", "mkv": "video", "avi": "video", "mov": "video", "webm": "video",
             "mp3": "video", "m4a": "video", "wav": "video",
             "png": "image", "jpg": "image", "jpeg": "image", "webp": "image", "tiff": "image", "tif": "image"}
        if ext in m: return m[ext]
    url = src.get("url", "").lower()
    if url.endswith(".pdf") or "pdf" in url: return "pdf"
    return "html"


def _chunk(source_id, source_name, chunk_type, text, idx, **kw):
    label = f"{idx:04d}" if isinstance(idx, int) else str(idx)
    return {"id": f"{source_id}_{chunk_type[:3]}_{label}",
            "source_id": source_id, "source_name": source_name,
            "type": chunk_type, "text": _clean(text),
            "word_count": len(text.split()), "section_heading": "", **kw}


# ---- PDF --------------------------------------------------------------------

def _split_paragraphs(text, min_words=15):
    """Split text into paragraph-level chunks by blank lines only.
    Short fragments are merged forward into the next chunk.
    No document-specific knowledge used.
    """
    import re as _re
    raw = [_re.sub(r"\s+", " ", block.replace("\n", " ")).strip()
           for block in _re.split(r"\n\s*\n", text)]
    raw = [b for b in raw if b]

    # Merge short fragments forward
    result = []
    for chunk in raw:
        if result and len(result[-1].split()) < min_words:
            result[-1] = result[-1] + " " + chunk
        else:
            result.append(chunk)
    return result if result else [_re.sub(r"\s+", " ", text).strip()]


def parse_pdf(src):
    sid, sname = src["id"], src["name"]
    path = _resolve_path(src)
    if not path or not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    tmp = path
    chunks = []
    n = _pdf_pages(tmp)
    para_idx = 0
    for page in range(1, n + 1):
        text = _pdf_text(tmp, page)
        img_b64 = _pdf_rasterize(tmp, page, sid)
        if text:
            paragraphs = _split_paragraphs(text, min_words=MIN_CHUNK_WORDS)
            for para in paragraphs:
                chunks.append(_chunk(sid, sname, "text_section",
                                     para, f"p{page:03d}_{para_idx:03d}",
                                     section_heading=f"Page {page}"))
                para_idx += 1
        if img_b64:
            chunks.append(_chunk(sid, sname, "figure",
                                 text[:80] if text else "Visual page",
                                 f"img_p{page:03d}", section_heading=f"Page {page}",
                                 image_b64=img_b64, vlm_description=None))
    return chunks


def _pdf_pages(pdf):
    try:
        res = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, encoding="utf-8", errors="replace")
        for ln in res.stdout.splitlines():
            if ln.startswith("Pages:"): return int(ln.split(":")[1].strip())
    except FileNotFoundError:
        pass  # poppler not in PATH -- use pypdf fallback
    try:
        from pypdf import PdfReader;
        return len(PdfReader(str(pdf)).pages)
    except Exception:
        return 1


def _pdf_text_pdfplumber(pdf, page):
    """Extract text using pdfplumber with column-aware layout detection.
    Detects two-column vs single-column pages using word position geometry.
    Returns text in reading order (left column top-to-bottom, then right column).
    """
    try:
        import pdfplumber
        with pdfplumber.open(str(pdf)) as doc:
            if page - 1 >= len(doc.pages):
                return ""
            pg = doc.pages[page - 1]
            words = pg.extract_words(x_tolerance=3, y_tolerance=3)
            if not words:
                return ""

            # Detect columns: if words cluster into two horizontal bands,
            # treat as two-column; otherwise single-column
            mid = pg.width / 2
            left_words = [w for w in words if w["x0"] < mid]
            right_words = [w for w in words if w["x0"] >= mid]

            # Heuristic: two-column if both sides have substantial content
            is_two_col = (
                    len(left_words) > 10 and len(right_words) > 10
                    and len(right_words) / max(len(left_words), 1) > 0.3
            )

            def col_to_text(wds):
                if not wds:
                    return ""
                wds = sorted(wds, key=lambda w: (round(w["top"] / 6), w["x0"]))
                lines, line, prev_top = [], [], wds[0]["top"]
                for w in wds:
                    if abs(w["top"] - prev_top) > 8:
                        lines.append(" ".join(line))
                        line = []
                    line.append(w["text"])
                    prev_top = w["top"]
                if line:
                    lines.append(" ".join(line))
                return "\n".join(lines)

            if is_two_col:
                left_text = col_to_text(left_words)
                right_text = col_to_text(right_words)
                # Preserve \n\n so _split_paragraphs can split on blank lines
                # Only clean within each column, not across the separator
                return left_text.strip() + "\n\n" + right_text.strip()
            else:
                return _clean(col_to_text(words))
    except Exception:
        return ""


def _pdf_text(pdf, page):
    # Try pdfplumber first (column-aware)
    text = _pdf_text_pdfplumber(pdf, page)
    if text and len(text.split()) > 10:
        return text
    # Fallback: pdftotext
    try:
        res = subprocess.run(["pdftotext", "-f", str(page), "-l", str(page), str(pdf), "-"],
                             capture_output=True, encoding="utf-8", errors="replace")
        if res.returncode == 0 and res.stdout.strip(): return _clean(res.stdout)
    except FileNotFoundError:
        pass
    try:
        from pdfminer.high_level import extract_text
        return _clean(extract_text(str(pdf), page_numbers=[page - 1]))
    except Exception:
        pass
    try:
        from pypdf import PdfReader
        r = PdfReader(str(pdf))
        if page - 1 < len(r.pages): return _clean(r.pages[page - 1].extract_text() or "")
    except Exception:
        pass
    return ""


def _pdf_rasterize(pdf, page, sid):
    stem = DATA_DIR / f"_tmp_{sid}_p{page:03d}"
    try:
        subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", "150",
                        "-png", "-singlefile", str(pdf), str(stem)], capture_output=True)
    except FileNotFoundError:
        pass  # poppler not in PATH -- images skipped, VLM pass will be empty
    img = Path(str(stem) + ".png")
    if img.exists():
        b64 = _file_to_b64(img);
        img.unlink();
        return b64
    return None


# ---- DOCX -------------------------------------------------------------------

def parse_docx(src):
    _require("docx", "python-docx")
    from docx import Document
    from docx.oxml.ns import qn
    from docx.oxml.text.paragraph import CT_P
    from docx.oxml.table import CT_Tbl
    from docx.text.paragraph import Paragraph
    from docx.table import Table

    sid, sname = src["id"], src["name"]
    path = _resolve_path(src)
    if not path or not path.exists():
        raise FileNotFoundError(
            f"DOCX not found: {path}\n"
            f"Drop the file into the docs/ folder:\n  {DOCS_DIR}\n"
            f"Then set \"path\": \"docs/{path.name if path else '?'}\" in SOURCES (config.py).")

    doc = Document(str(path))
    H_MAP = {"Title": 0, "Heading 1": 1, "Heading 2": 2, "Heading 3": 3, "Heading 4": 4, "Heading 5": 5}
    chunks, chain, cur_h, buf = [], [], "", []
    sec_idx = fig_idx = 0

    def flush():
        nonlocal sec_idx
        if len(buf) < MIN_CHUNK_WORDS: return
        bc = " > ".join(chain)
        chunks.append(_chunk(sid, sname, "text_section",
                             (f"[Section: {bc}] " if bc else "") + " ".join(buf), sec_idx,
                             section_heading=cur_h))
        sec_idx += 1

    for child in doc.element.body:
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            style = para.style.name if para.style else ""
            if style in H_MAP:
                flush();
                buf = buf[-SECTION_CHUNK_OVERLAP_WORDS:]
                htxt = para.text.strip()
                if htxt:
                    chain = chain[:H_MAP[style]] + [htxt];
                    cur_h = htxt
            elif para.text.strip():
                buf.extend(para.text.strip().split())
            # Embedded images
            for run in para.runs:
                for blip in run._r.findall(".//" + qn("a:blip")):
                    rId = blip.get(qn("r:embed"))
                    if rId and rId in doc.part.rels:
                        rel = doc.part.rels[rId]
                        if "image" in rel.reltype:
                            cap = para.text.strip() or f"Image in: {cur_h}"
                            cap = " ".join(cap.split()[:MAX_FIGURE_CAPTION_WORDS])
                            chunks.append(_chunk(sid, sname, "figure", f"[FIGURE] {cap}", fig_idx,
                                                 section_heading=cur_h,
                                                 image_b64=_img_to_b64(rel.target_part.blob), vlm_description=None))
                            fig_idx += 1
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            rows = [" | ".join(c.text.strip() for c in row.cells if c.text.strip())
                    for row in tbl.rows[:25]]
            rows = [r for r in rows if r]
            if rows:
                chunks.append(_chunk(sid, sname, "table",
                                     "[TABLE] " + " // ".join(rows), len(chunks), section_heading=cur_h))
    flush()
    return chunks


# ---- Text / Markdown --------------------------------------------------------

def parse_text(src):
    sid, sname = src["id"], src["name"]
    path = _resolve_path(src)
    if not path or not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".md":
        return _chunk_md(raw, sid, sname)
    return _chunk_txt(raw, sid, sname, "text_section")


def _chunk_md(text, sid, sname):
    chunks, heading, idx = [], "", 0
    for part in re.split(r"^(#{1,5}\s+.+)$", text, flags=re.MULTILINE):
        m = re.match(r"^(#{1,5})\s+(.+)$", part)
        if m:
            heading = m.group(2).strip()
        elif part.strip() and len(part.split()) >= MIN_CHUNK_WORDS:
            chunks.append(_chunk(sid, sname, "text_section",
                                 (f"[Section: {heading}] " if heading else "") + part.strip(), idx,
                                 section_heading=heading))
            idx += 1
    return chunks


def _chunk_txt(text, sid, sname, ctype):
    chunks, buf, idx = [], [], 0

    def flush():
        nonlocal idx
        if len(buf) >= MIN_CHUNK_WORDS:
            chunks.append(_chunk(sid, sname, ctype, " ".join(buf), idx));
            idx += 1

    for para in [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]:
        buf.extend(para.split())
        if len(buf) >= 400: flush(); buf = buf[-SECTION_CHUNK_OVERLAP_WORDS:]
    flush()
    return chunks


# ---- Transcript (.srt / .vtt / .txt) ----------------------------------------

def parse_transcript(src):
    sid, sname = src["id"], src["name"]
    path = _resolve_path(src)
    if not path or not path.exists():
        raise FileNotFoundError(f"Transcript not found: {path}")
    raw = path.read_text(encoding="utf-8", errors="replace")
    ext = path.suffix.lower()
    if ext == ".srt":
        pat = re.compile(
            r"\d+\s*\n(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*\n((?:.+\n?)+?)(?=\n\d+\n|\Z)",
            re.MULTILINE)
    elif ext == ".vtt":
        pat = re.compile(
            r"(\d{2}:\d{2}:\d{2}[\.,]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[\.,]\d{3})[^\n]*\n((?:[^>\n].+\n?)+?)(?=\n\d{2}:|\Z)",
            re.MULTILINE)
    else:
        chunks = _chunk_txt(raw, sid, sname, "transcript")
        for c in chunks: c["type"] = "transcript"
        return chunks
    entries = [(m.group(1), m.group(2), m.group(3).replace("\n", " ").strip()) for m in pat.finditer(raw)]
    return _merge_tx(entries, sid, sname)


def _merge_tx(entries, sid, sname):
    chunks, buf, t0, t1, idx = [], [], "", "", 0
    for start, end, text in entries:
        if not t0: t0 = start
        t1 = end;
        buf.append(text)
        if len(buf) >= 20:
            ts = f"{t0} --> {t1}"
            chunks.append(_chunk(sid, sname, "transcript", f"[{ts}] {' '.join(buf)}", idx,
                                 section_heading=ts, timestamp_start=t0, timestamp_end=t1))
            buf = buf[-3:];
            t0 = "";
            idx += 1
    if buf and len(" ".join(buf).split()) >= MIN_CHUNK_WORDS:
        ts = f"{t0} --> {t1}"
        chunks.append(_chunk(sid, sname, "transcript", f"[{ts}] {' '.join(buf)}", idx,
                             section_heading=ts, timestamp_start=t0, timestamp_end=t1))
    return chunks


# ---- Standalone image -------------------------------------------------------

def parse_image(src):
    sid, sname = src["id"], src["name"]
    path = _resolve_path(src)
    if not path or not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    return [_chunk(sid, sname, "figure",
                   f"[FIGURE] {src.get('caption', sname)}", 0,
                   image_b64=_file_to_b64(path), vlm_description=None)]


# ---- VLM pass ---------------------------------------------------------------

VLM_PROMPT = (
    "You are a surgical anatomy expert reviewing an image from a medical document "
    "about laparoscopic cholecystectomy.\n\n"
    "Describe what you see, focusing on:\n"
    "- Intraoperative photo: anatomical structures, spatial relationships, operative step, instruments\n"
    "- Diagram: structures labeled, concept illustrated\n"
    "- Patient information graphic: recovery timeline / pathway shown\n"
    "- Table or chart: key data\n\n"
    "Caption: {caption}\n\n"
    "Factual, specific description in 2-4 sentences."
)


def run_vlm_pass(chunks, llm):
    figs = [c for c in chunks if c.get("type") == "figure" and c.get("image_b64")]
    if not figs: print("[vlm] No images to describe"); return chunks
    print(f"[vlm] Describing {len(figs)} images with {llm.vlm_model} ...")
    done = 0
    for chunk in chunks:
        if chunk.get("type") != "figure" or not chunk.get("image_b64"): continue
        try:
            desc = llm.describe_image(chunk["image_b64"], VLM_PROMPT.format(caption=chunk.get("text", "")))
            chunk["vlm_description"] = desc
            chunk["text"] = f"{chunk['text']} [VLM: {desc}]"
            chunk["word_count"] = len(chunk["text"].split())
            done += 1
            print(f"  [{done}/{len(figs)}] {chunk['id']}: {desc[:80]} ...")
        except Exception as e:
            print(f"  [{done}/{len(figs)}] {chunk['id']}: FAILED ({e})")
    return chunks


# ---- Proposition pass -------------------------------------------------------

PROP_PROMPT = (
    "Extract the key factual claims from the following surgical text.\n"
    "Output ONLY a JSON array of strings. Each string must be a single, complete, "
    "self-contained factual claim. Aim for 3-8 claims.\n"
    "No markdown fences, no prose -- just the JSON array.\n\nText:\n{text}"
)


def run_proposition_pass(chunks, llm):
    eligible = [c for c in chunks if c.get("type") in ("text_section", "transcript") and c.get("word_count", 0) > 80]
    print(f"[props] Decomposing {len(eligible)} chunks ...")
    new = []
    for i, chunk in enumerate(eligible, 1):
        try:
            raw = llm.generate(PROP_PROMPT.format(text=chunk["text"][:1500]),
                               max_tokens=MAX_TOKENS_PROPOSE, temperature=TEMPERATURE_PROPOSE, stop=["```"])
            raw = re.sub(r"^```json\s*|^```\s*|```$", "", raw, flags=re.MULTILINE).strip()
            m = re.search(r"\[.*\]", raw, re.DOTALL)
            if not m: continue
            props = json.loads(m.group())
            section = chunk.get("section_heading", "")
            for j, prop in enumerate(props):
                if not isinstance(prop, str) or len(prop.split()) < 6: continue
                prefix = f"[Proposition from: {section}] " if section else ""
                new.append(_chunk(chunk["source_id"], chunk["source_name"], "proposition",
                                  prefix + prop, f"{chunk['id']}_p{j:02d}",
                                  section_heading=section, parent_chunk_id=chunk["id"]))
        except Exception:
            pass
        if i % 20 == 0: print(f"  {i}/{len(eligible)} ...")
    print(f"[props] Created {len(new)} proposition chunks")
    return chunks + new


# ---- Video ------------------------------------------------------------------
# Extracts: keyframes (VLM-described) + audio transcript (Whisper)
#
# Windows setup:
#   ffmpeg:         winget install -e --id Gyan.FFmpeg
#   faster-whisper: pip install faster-whisper   (GPU, recommended)
#   openai-whisper: pip install openai-whisper   (fallback)
#   VLM frames:    ollama pull llava:13b-v1.6-q4_K_M
#
# Source options:
#   "frame_interval": 30      seconds between keyframes (default 30)
#   "whisper_model":  "base"  tiny/base/small/medium/large

def _video_duration(path):
    """Return video duration in seconds via ffprobe."""
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, encoding="utf-8", errors="replace")
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0


def _scene_timestamps(path, threshold=0.35, min_interval=10):
    """
    Return list of scene-change timestamps (seconds) using ffmpeg scene detection.
    threshold: 0.0-1.0, lower = more sensitive (more scenes detected).
    min_interval: minimum seconds between frames.
    Falls back to uniform sampling if ffmpeg scene detect fails.
    """
    res = subprocess.run([
        "ffmpeg", "-i", str(path),
        "-vf", f"select=gt(scene\\,{threshold}),showinfo",
        "-f", "null", "-"
    ], capture_output=True, encoding="utf-8", errors="replace")

    timestamps = []
    last = -min_interval
    for line in res.stderr.splitlines():
        # showinfo prints: pts_time:X.XXX
        m = re.search(r"pts_time:([\d.]+)", line)
        if m:
            t = float(m.group(1))
            if t - last >= min_interval:
                timestamps.append(t)
                last = t

    if not timestamps:
        # Fallback: uniform every 30s
        dur = _video_duration(path)
        if dur > 0:
            timestamps = [i * 30 for i in range(int(dur / 30) + 1)]

    return timestamps


def parse_video(src):
    sid, sname = src["id"], src["name"]
    path = _resolve_path(src)
    if not path or not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    chunks = []
    dur = _video_duration(path)
    print(f"  duration: {int(dur // 60)}m{int(dur % 60)}s")

    # -- 1. Audio transcript (Whisper) ----------------------------------------
    # Run FIRST -- faster than VLM, gives us timestamped text to pair with frames
    whisper_model = src.get("whisper_model", "base")
    tx_segments = _transcribe_whisper_segments(path, whisper_model)

    if tx_segments:
        # Full transcript as merged chunks
        chunks.extend(_segments_to_chunks(tx_segments, sid, sname))
        print(f"  transcript: {len(tx_segments)} segments -> "
              f"{sum(1 for c in chunks if c['type'] == 'transcript')} chunks")
    else:
        # Fallback: embedded subtitles
        srt = DATA_DIR / f"_tmp_{sid}.srt"
        subprocess.run(["ffmpeg", "-y", "-i", str(path), str(srt)], capture_output=True)
        if srt.exists():
            tx = srt.read_text(encoding="utf-8", errors="replace");
            srt.unlink()
            chunks.extend(_parse_tx_text(tx, sid, sname, ".srt"))
        else:
            print("  [transcript] no audio/subtitles found")

    # -- 2. Keyframe extraction (scene detection) -----------------------------
    # Use manual frame_interval if set, else scene detection
    if "frame_interval" in src:
        interval = src["frame_interval"]
        if dur > 0:
            timestamps = [i * interval for i in range(int(dur / interval) + 1)]
        else:
            timestamps = []
    else:
        timestamps = _scene_timestamps(path)

    print(f"  extracting {len(timestamps)} frames (scene detection) ...")

    frames_dir = DATA_DIR / f"_frames_{sid}"
    frames_dir.mkdir(parents=True, exist_ok=True)

    for fi, ts_sec in enumerate(timestamps):
        ts_str = f"{int(ts_sec // 3600):02d}:{int((ts_sec % 3600) // 60):02d}:{ts_sec % 60:05.2f}"
        out_png = frames_dir / f"frame_{fi:04d}.png"
        subprocess.run([
            "ffmpeg", "-y", "-ss", str(ts_sec), "-i", str(path),
            "-frames:v", "1", "-q:v", "2", str(out_png)
        ], capture_output=True)
        if not out_png.exists():
            continue

        # Find nearest transcript text for this timestamp
        nearby_tx = _transcript_near(tx_segments if tx_segments else [], ts_sec, window=15)

        text = f"[VIDEO FRAME t={ts_str}] {sname}"
        if nearby_tx:
            text += f" | spoken: {nearby_tx}"

        try:
            b64 = _file_to_b64(out_png);
            out_png.unlink()
        except Exception:
            continue

        chunks.append(_chunk(sid, sname, "figure", text, f"frame_{fi:04d}",
                             section_heading=f"t={ts_str}",
                             image_b64=b64, vlm_description=None,
                             video_timestamp=ts_str, video_path=str(path)))

    try:
        frames_dir.rmdir()
    except Exception:
        pass

    n_frames = sum(1 for c in chunks if c.get("type") == "figure")
    n_tx = sum(1 for c in chunks if c.get("type") == "transcript")
    print(f"  video done: {n_frames} frames, {n_tx} transcript chunks")
    return chunks


def _transcribe_whisper_segments(video_path, model_size="base"):
    """Return list of (start, end, text) tuples from Whisper. Returns [] on failure.

    CUDA 13.x compatibility note:
      faster-whisper bundles CUDA 12 libs which break on CUDA 13.
      Fix: pip install ctranslate2 --extra-index-url https://pypi.nvidia.com
      Or:  set CUDA_VISIBLE_DEVICES=-1 to force CPU mode.
    """
    # Try faster-whisper
    try:
        import warnings
        warnings.filterwarnings("ignore", category=UserWarning, module="ctranslate2")
        warnings.filterwarnings("ignore", message="pkg_resources")
        from faster_whisper import WhisperModel
        # Detect if CUDA 12 libs are missing (incompatible with CUDA 13+).
        # If so, skip all CUDA attempts and go straight to CPU.
        from config import WHISPER_USE_CUDA
        devices = [("cuda", "float16"), ("cpu", "int8")] if WHISPER_USE_CUDA else [("cpu", "int8")]
        for device, compute in devices:
            try:
                m = WhisperModel(model_size, device=device, compute_type=compute)
                segs, _ = m.transcribe(str(video_path), beam_size=5, word_timestamps=False)
                print(f"  [whisper] faster-whisper ({device}/{compute})")
                return [(s.start, s.end, s.text.strip()) for s in segs]
            except Exception as e:
                err = str(e)
                if device == "cpu":
                    print(f"  [whisper] cpu failed: {err[:80]}")
                    break
                print(f"  [whisper] {device}/{compute} unavailable, falling back to cpu ...")
                devices = [("cpu", "int8")]
                continue
    except ImportError:
        pass

    # Try openai-whisper (uses PyTorch, handles CUDA 13 natively)
    try:
        import whisper, torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        result = whisper.load_model(model_size, device=dev).transcribe(str(video_path))
        print(f"  [whisper] openai-whisper ({dev})")
        return [(s["start"], s["end"], s["text"].strip()) for s in result.get("segments", [])]
    except ImportError:
        pass

    print("  [whisper] not installed.")
    print("  Install: pip install openai-whisper")
    print("  Or for faster-whisper on CUDA 13:")
    print("    pip install ctranslate2 --extra-index-url https://pypi.nvidia.com")
    print("    pip install faster-whisper")
    return []


def _segments_to_chunks(segments, sid, sname):
    """Merge Whisper segments into ~30s transcript chunks."""
    chunks, buf, t0, t1, idx = [], [], 0.0, 0.0, 0
    for start, end, text in segments:
        if not buf: t0 = start
        t1 = end;
        buf.append(text)
        span = t1 - t0
        if span >= 30 or len(buf) >= 20:
            ts = f"{_s2ts(t0)} --> {_s2ts(t1)}"
            joined = " ".join(buf)
            chunks.append(_chunk(sid, sname, "transcript",
                                 f"[{ts}] {joined}", f"tx_{idx:04d}",
                                 section_heading=ts, timestamp_start=_s2ts(t0), timestamp_end=_s2ts(t1)))
            buf = [];
            idx += 1
    if buf:
        ts = f"{_s2ts(t0)} --> {_s2ts(t1)}"
        chunks.append(_chunk(sid, sname, "transcript",
                             f"[{ts}] {' '.join(buf)}", f"tx_{idx:04d}",
                             section_heading=ts, timestamp_start=_s2ts(t0), timestamp_end=_s2ts(t1)))
    return chunks


def _transcript_near(segments, ts_sec, window=15):
    """Return transcript text spoken within ±window seconds of ts_sec."""
    nearby = [text for start, end, text in segments
              if abs((start + end) / 2 - ts_sec) <= window]
    return " ".join(nearby)[:200] if nearby else ""


def _s2ts(s):
    s = float(s)
    return f"{int(s // 3600):02d}:{int((s % 3600) // 60):02d}:{s % 60:06.3f}"


def _transcribe_whisper(video_path, model_size="base"):
    try:
        from faster_whisper import WhisperModel
        m = WhisperModel(model_size, device="cuda", compute_type="float16")
        segs, _ = m.transcribe(str(video_path), beam_size=5)
        return "\n\n".join(f"{_s2ts(s.start)} --> {_s2ts(s.end)}\n{s.text.strip()}" for s in segs)
    except ImportError:
        pass
    try:
        import whisper
        result = whisper.load_model(model_size).transcribe(str(video_path))
        return "\n\n".join(
            f"{_s2ts(s['start'])} --> {_s2ts(s['end'])}\n{s['text'].strip()}"
            for s in result.get("segments", []))
    except ImportError:
        print("  [whisper] Not installed: pip install faster-whisper")
    return ""


def _s2ts(s):
    s = float(s)
    return f"{int(s // 3600):02d}:{int((s % 3600) // 60):02d}:{s % 60:06.3f}"


def _parse_tx_text(raw, sid, sname, ext):
    if "-->" in raw:
        if ext == ".vtt":
            pat = re.compile(
                r"(\d{2}:\d{2}:\d{2}[\.,]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[\.,]\d{3})[^\n]*\n"
                r"((?:[^>\n].+\n?)+?)(?=\n\d{2}:|\Z)", re.MULTILINE)
        else:
            pat = re.compile(
                r"\d+\s*\n(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*\n"
                r"((?:.+\n?)+?)(?=\n\d+\n|\Z)", re.MULTILINE)
        entries = [(m.group(1), m.group(2), m.group(3).replace("\n", " ").strip()) for m in pat.finditer(raw)]
        return _merge_tx(entries, sid, sname)
    return _chunk_txt(raw, sid, sname, "transcript")


# ---- Dispatcher + entry point -----------------------------------------------

def parse_source(src):
    kind = _detect_type(src)
    dispatch = {"pdf": parse_pdf, "docx": parse_docx,
                "txt": parse_text, "md": parse_text, "transcript": parse_transcript, "image": parse_image,
                "video": parse_video}
    if kind not in dispatch: raise ValueError(f"Unknown type: {kind!r}")
    return dispatch[kind](src)


def _build_source_list() -> list[dict]:
    """Merge static SOURCES with auto-discovered docs/ files. No duplicates."""
    from autodiscover import discover_docs
    # Collect known ids from static sources
    known_ids = {src["id"] for src in SOURCES}
    # Also match by path stem to avoid re-adding manually listed local files
    known_stems = set()
    for src in SOURCES:
        p = src.get("path")
        if p: known_stems.add(Path(p).stem.lower())

    discovered = []
    for src in discover_docs(DOCS_DIR, known_ids=set(known_ids)):
        stem = Path(src["path"]).stem.lower()
        if stem not in known_stems:
            discovered.append(src)
            known_stems.add(stem)

    combined = list(SOURCES) + discovered
    print(f"[ingest] Sources: {len(SOURCES)} configured + {len(discovered)} auto-discovered = {len(combined)} total")
    return combined


def ingest_all(force=False, skip_vlm=False, skip_props=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    if CHUNKS_FILE.exists() and not force:
        with open(CHUNKS_FILE) as f: data = json.load(f)
        print(f"[ingest] Loaded {len(data)} cached chunks from {CHUNKS_FILE}")
        return data

    all_sources = _build_source_list()
    all_chunks = []
    for src in all_sources:
        kind = _detect_type(src)
        loc = src.get("path") or src.get("url", "?")
        print(f"\n[ingest] [{src['id']}] {src['name']}  ({kind})\n         {loc}")
        try:
            chunks = parse_source(src)
            by_type = {}
            for c in chunks: by_type[c["type"]] = by_type.get(c["type"], 0) + 1
            print(f"         -> {len(chunks)} chunks: {by_type}")
            all_chunks.extend(chunks);
            time.sleep(0.5)
        except Exception as e:
            print(f"         -> FAILED: {e}")
            all_chunks.append(_chunk(src["id"], src["name"], "text_section",
                                     f"[Document unavailable: {src['name']} -- {e}]", 0))

    if not skip_vlm:
        has_images = any(c.get("image_b64") for c in all_chunks)
        if has_images:
            try:
                from llm_backend import get_llm;
                llm = get_llm()
                if hasattr(llm, "describe_image") and getattr(llm, "vlm_model", None):
                    all_chunks = run_vlm_pass(all_chunks, llm)
                else:
                    print("[vlm] Backend has no VLM -- skipping\n      ollama pull llava:13b-v1.6-q4_K_M")
            except Exception as e:
                print(f"[vlm] Skipped: {e}")
        else:
            print("[vlm] No images -- skipping")
    else:
        print("[vlm] Skipped (--skip-vlm)")

    for c in all_chunks: c.pop("image_b64", None)

    if not skip_props:
        try:
            from llm_backend import get_llm
            all_chunks = run_proposition_pass(all_chunks, get_llm())
        except Exception as e:
            print(f"[props] Skipped: {e}")
    else:
        print("[props] Skipped (--skip-props)")

    with open(CHUNKS_FILE, "w") as f:
        json.dump(all_chunks, f, indent=2)
    by_type = {}
    for c in all_chunks: by_type[c["type"]] = by_type.get(c["type"], 0) + 1
    print(f"\n[ingest] Saved {len(all_chunks)} chunks -> {CHUNKS_FILE}")
    print(f"         Types: {by_type}")
    return all_chunks


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ingest documents into the RAG pipeline.")
    ap.add_argument("--force", action="store_true", help="Re-process even if chunks.json exists")
    ap.add_argument("--skip-vlm", action="store_true", help="Skip LLaVA image description")
    ap.add_argument("--skip-props", action="store_true", help="Skip proposition decomposition")
    ap.add_argument("--list", action="store_true", help="List configured sources and exit")
    args = ap.parse_args()
    if args.list:
        all_sources = _build_source_list()
        print(f"\nAll sources ({len(all_sources)}):")
        for src in all_sources:
            kind = _detect_type(src)
            loc = src.get("path") or src.get("url", "")
            note = ""
            if src.get("path"):
                p = _resolve_path(src)
                note = " [EXISTS]" if (p and p.exists()) else " [NOT FOUND]"
            auto = " (auto)" if src.get("id") not in {s["id"] for s in SOURCES} else ""
            print(f"  [{src['id']:20s}] {kind:12s} {src['name']}{auto}")
            print(f"  {'':22} {loc}{note}")
        print(f"\nDrop local files in:  {DOCS_DIR}")
        sys.exit(0)
    ingest_all(force=args.force, skip_vlm=args.skip_vlm, skip_props=args.skip_props)
