"""
config.py -- All settings. Edit here to change models, backends, RAG params.

ADDING DOCUMENTS
----------------
Each entry in SOURCES can point to a URL or a local file.
The "type" field is inferred automatically from the file extension if not set,
but you can override it explicitly.

Supported local file types:
  pdf   -- PDF file (text + images extracted per page)
  docx  -- Word document (paragraphs, headings, embedded images, tables)
  html  -- HTML file saved locally
  txt   -- Plain text file
  md    -- Markdown file
  image -- Single image file (jpg, png, etc.) -- passed directly to VLM
  transcript -- Plain text transcript of a video (srt, vtt, txt)
  video      -- Video file (.mp4 .mkv .mov .avi .webm) or audio (.mp3 .m4a .wav)
               Extracts keyframes (VLM-described) + audio transcript (Whisper)

Example local sources:
  {"id": "my_pdf",  "name": "My Paper",    "path": "docs/paper.pdf"}
  {"id": "my_docx", "name": "My Protocol", "path": "docs/protocol.docx"}
  {"id": "vid_tx",  "name": "Video notes", "path": "docs/video_transcript.txt", "type": "transcript"}
  {"id": "fig1",    "name": "CVS diagram", "path": "docs/cvs_diagram.png",       "type": "image"}

Paths can be absolute or relative to the project root (surgical-v2/).
"""
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CHUNKS_FILE = DATA_DIR / "chunks.json"
# ---- Local documents folder -------------------------------------------------
# Drop any local files here; list them in SOURCES below.
DOCS_DIR = BASE_DIR / "docs"

# ---- Backends ---------------------------------------------------------------
# Primary text LLM: "ollama" or "llama_cpp"
BACKEND = "ollama"

OLLAMA_HOST = "http://localhost:11434"

# Text generation model (RTX 3090 options):
#   mistral:7b-instruct-q4_K_M  ~4.4 GB  fast, good JSON
#   mistral:7b-instruct-q8_0    ~7.7 GB  better quality
#   mistral-nemo:12b-q4_K_M     ~7.5 GB  best quality under 12GB
# RTX 3090 model options (change here only):
#   mistral:7b-instruct-q4_K_M   ~4.4 GB  current default
#   qwen2.5:32b-instruct-q4_K_M  ~20 GB   RECOMMENDED -- much better instruction following
#   mistral-nemo:12b-q4_K_M      ~7.5 GB  good middle ground
OLLAMA_MODEL = "mistral-nemo:12b-instruct-2407-q4_K_M"

# VLM for image description (RTX 3090 options):
#   llava:13b-v1.6-vicuna-q4_K_M  ~9 GB  -- best medical image understanding
#   llava:7b-v1.6-q4_K_M   ~5 GB  -- faster, slightly lower quality
#   moondream:1.8b          ~1.5 GB -- very fast, lower quality
OLLAMA_VLM = "llava:13b-v1.6-vicuna-q4_K_M"

# Dense embedding model for hybrid retrieval:
#   nomic-embed-text   768-dim, ~270 MB, excellent quality
OLLAMA_EMBED = "nomic-embed-text"

# llama.cpp direct (only when BACKEND = "llama_cpp")
LLAMACPP_MODEL_PATH = BASE_DIR / "models" / "mistral-7b-instruct-v0.2.Q4_K_M.gguf"
LLAMACPP_N_GPU_LAYERS = -1
LLAMACPP_N_CTX = 8192

# ---- Generation params ------------------------------------------------------
TEMPERATURE_CLASSIFY = 0.0
TEMPERATURE_ANSWER = 0.2
TEMPERATURE_PROPOSE = 0.1
MAX_TOKENS_CLASSIFY = 200  # 32b follows instructions well, needs fewer tokens to plan
MAX_TOKENS_ANSWER = 500  # raised to fit ERAS full list; step answers use far fewer
MAX_TOKENS_PROPOSE = 600
MAX_TOKENS_VLM = 400

# ---- Chunking params --------------------------------------------------------
SECTION_CHUNK_OVERLAP_WORDS = 40
MIN_CHUNK_WORDS = 15
MAX_FIGURE_CAPTION_WORDS = 300

# ---- Retrieval params -------------------------------------------------------
TOP_K_FINAL = 15
MAX_QUERIES = 3

# ---- Sources ----------------------------------------------------------------
# All sources are auto-discovered from docs/ by autodiscover.py.
# Drop any PDF, DOCX, video, image, or transcript into docs/ and re-run ingest.
# No manual configuration needed.
#
# Optional per-file overrides (add to autodiscover.py OVERRIDES dict if needed):
#   frame_interval  -- video: seconds between frames (default: scene-detect)
#   whisper_model   -- video: tiny/base/small/medium/large (default: base)

SOURCES = []  # populated automatically by autodiscover at ingest time

# ---- Whisper (audio transcription) -----------------------------------------
# Set to True only if cuDNN 9 is installed and ctranslate2 CUDA build works.
# On CUDA 13 without cuDNN 9: leave False (CPU transcription, ~4min for 8min video).
WHISPER_USE_CUDA = False
WHISPER_MODEL = "base"  # tiny / base / small / medium / large

# ---- Vector database --------------------------------------------------------
# ChromaDB: persistent, local, no server required.
CHROMA_DIR = DATA_DIR / "chroma"  # where ChromaDB stores its files
CHROMA_COLLECTION = "surgical_chunks"  # collection name
