"""
build_index.py -- Build ChromaDB vector index from chunks.json.

Embeds all chunks using nomic-embed-text (Ollama) or llama-cpp embeddings,
stores them in data/chroma/ as a persistent ChromaDB collection.

Run after ingesting:
  python src/build_index.py
  python src/build_index.py --force   # wipe and rebuild
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import CHUNKS_FILE, CHROMA_DIR, CHROMA_COLLECTION

BATCH = 32  # embed N chunks per API call


def build_index(force: bool = False):
    try:
        import chromadb
    except ImportError:
        sys.exit("Missing: pip install chromadb")

    if not CHUNKS_FILE.exists():
        sys.exit(f"No chunks at {CHUNKS_FILE} -- run: python src/ingest.py first")

    with open(CHUNKS_FILE) as f:
        chunks = json.load(f)

    embeddable = [c for c in chunks if c.get("word_count", 0) >= 5]
    print(f"[index] {len(embeddable)}/{len(chunks)} chunks to embed")

    from llm_backend import get_llm
    llm = get_llm()

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Wipe existing collection if force or it exists
    existing = [c.name for c in client.list_collections()]
    if CHROMA_COLLECTION in existing:
        if force:
            client.delete_collection(CHROMA_COLLECTION)
            print("[index] Deleted existing collection")
        else:
            col = client.get_collection(CHROMA_COLLECTION)
            print(f"[index] Collection already exists ({col.count()} vectors) -- use --force to rebuild")
            return

    col = client.create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "l2"},  # L2 distance; retriever converts to similarity
    )

    ok = fail = 0
    for i in range(0, len(embeddable), BATCH):
        batch = embeddable[i:i + BATCH]
        texts = [c["text"][:1200] for c in batch]
        ids = [c["id"] for c in batch]
        metas = [{"source_id": c.get("source_id", ""),
                  "source_name": c.get("source_name", ""),
                  "type": c.get("type", ""),
                  "section": c.get("section_heading", "")[:100]}
                 for c in batch]
        try:
            vecs = llm.embed(texts)
            col.add(ids=ids, embeddings=vecs, documents=texts, metadatas=metas)
            ok += len(batch)
        except Exception as e:
            print(f"  batch {i // BATCH + 1} failed: {e}")
            fail += len(batch)

        if (i // BATCH + 1) % 10 == 0:
            pct = min(100, (i + BATCH) * 100 // len(embeddable))
            print(f"  {pct}% ({i + BATCH}/{len(embeddable)}) ok={ok} fail={fail}")

    print(f"[index] Done. {col.count()} vectors in ChromaDB at {CHROMA_DIR}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    build_index(force=args.force)
