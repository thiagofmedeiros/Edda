"""
retriever.py -- ChromaDB-only dense vector retrieval.

chunks.json is still used as a lookup table for full chunk text and metadata,
since ChromaDB stores embeddings + minimal metadata but not the full VLM descriptions.

Type-based score boosting applied post-retrieval.
"""
import json

from config import CHUNKS_FILE, CHROMA_DIR, CHROMA_COLLECTION, TOP_K_FINAL

TYPE_BOOST = {
    "figure": 1.20,
    "proposition": 1.30,  # boosted: atomic claims, higher precision
    "table": 1.10,
    "transcript": 1.05,
    "text_section": 0.95,  # reduced: long paragraphs dilute signal
    "video_ref": 0.85,
}


class Retriever:

    def __init__(self, chunks: list[dict], llm=None):
        self.chunks = chunks
        self.llm = llm
        self._id_map = {c["id"]: c for c in chunks}
        self._col = None
        self._load_chroma()

        if self._col:
            print(f"[retriever] ChromaDB  ({len(chunks)} chunks, {self._col.count()} vectors)")
        else:
            print(f"[retriever] No ChromaDB index found -- run: python src/build_index.py")

    def _load_chroma(self):
        try:
            import chromadb
            client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            names = [c.name for c in client.list_collections()]
            if CHROMA_COLLECTION in names:
                col = client.get_collection(CHROMA_COLLECTION)
                if col.count() > 0:
                    self._col = col
        except Exception as e:
            print(f"[retriever] ChromaDB load warning: {e}")

    def search(self, query: str, top_k: int = TOP_K_FINAL) -> list[dict]:
        if not self._col or not self.llm:
            return []
        try:
            qemb = self.llm.embed([query])[0]
            n = min(top_k, self._col.count())
            res = self._col.query(
                query_embeddings=[qemb],
                n_results=n,
                include=["distances"],
            )
            out = []
            for cid, dist in zip(res["ids"][0], res["distances"][0]):
                chunk = self._id_map.get(cid)
                if not chunk:
                    continue
                chunk = dict(chunk)
                sim = 1.0 / (1.0 + dist)  # L2 distance -> similarity score
                boost = TYPE_BOOST.get(chunk.get("type", "text_section"), 1.0)
                chunk["score"] = round(sim * boost, 5)
                out.append(chunk)
            out.sort(key=lambda x: -x["score"])
            return out
        except Exception as e:
            print(f"[retriever] Search error: {e}")
            return []

    def search_multi(self, queries: list[str], top_k: int = TOP_K_FINAL) -> list[dict]:
        seen: dict[str, dict] = {}
        # Retrieve more per query so propositions have chance to surface
        per_query_k = min(top_k * 2, self._col.count() if self._col else top_k)
        for q in queries:
            for c in self.search(q, top_k=per_query_k):
                if c["id"] not in seen or c["score"] > seen[c["id"]]["score"]:
                    seen[c["id"]] = c
        return sorted(seen.values(), key=lambda x: -x["score"])[:top_k]


def load_retriever(llm=None) -> Retriever:
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"No chunks at {CHUNKS_FILE}\nRun: python src/ingest.py")
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    return Retriever(chunks, llm=llm)
