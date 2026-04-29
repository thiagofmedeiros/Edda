"""
agent.py -- LangChain surgical assistant.

Uses LangChain components (ChatOllama, @tool, SystemMessage/HumanMessage)
but a simple manual Plan->Act->Reason loop instead of create_react_agent.
This gives full control over the final answer while keeping LangChain's
LLM and vectorstore abstractions.
"""
import json, logging, re, sys, time
from pathlib import Path

logging.getLogger("langgraph").setLevel(logging.ERROR)
logging.getLogger("langchain").setLevel(logging.ERROR)

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    OLLAMA_MODEL, CHUNKS_FILE, TOP_K_FINAL, MAX_TOKENS_ANSWER,
)
from retriever import load_retriever
from llm_backend import get_llm as _get_llm

# ── Shared state ──────────────────────────────────────────────────────────────
_retriever = None


# ── Tools ─────────────────────────────────────────────────────────────────────

@tool
def retrieve_chunks(query: str) -> str:
    """Semantic search of the clinical document corpus."""
    if _retriever is None:
        return "Retriever not initialised."
    chunks = _retriever.search(query, top_k=TOP_K_FINAL)
    results = []
    for i, c in enumerate(chunks, 1):
        text = c.get("text", "")[:400]
        text = re.sub(r"^\[Proposition from:[^\]]*\]\s*", "", text)
        text = re.sub(r"^\[Page \d+\]\s*", "", text)
        tokens = text.split()
        if len(tokens) < 8:
            continue
        short = sum(1 for t in tokens if len(t) <= 2)
        if len(tokens) > 6 and short / len(tokens) > 0.45:
            continue
        source = c.get("source_name", "")
        results.append(f"[{i}] ({source}) {text}")
    return "\n".join(results) if results else "No relevant evidence found."


@tool
def search_pubmed(query: str) -> str:
    """Search live PubMed for peer-reviewed surgical literature."""
    from pubmed import search_pubmed as _search, format_pubmed_results
    return format_pubmed_results(_search(query, max_results=3))


TOOLS = {t.name: t for t in [retrieve_chunks, search_pubmed]}

# ── Prompts ───────────────────────────────────────────────────────────────────

_PLAN_SYSTEM = """You are planning how to answer a question about laparoscopic cholecystectomy.
Output ONLY valid JSON — no prose, no markdown.

Rules:
- Always include retrieve_chunks with the question's full key phrase as the query (e.g. "critical view of safety", "cystic duct dissection risks", "ERAS recommendations").
- Add search_pubmed for: latest evidence, complication rates, risks, recommendations, recovery protocols, or postoperative care.
- Generate 2 retrieval_queries:
  * First: the question's exact core noun phrase (technical terminology as written)
  * Second: a plain everyday rephrasing (e.g. "pain relief after surgery", "going home after operation", "walking after gallbladder removal")

Output format:
{"tool_calls":[{"tool":"retrieve_chunks","args":{"query":"..."}},{"tool":"search_pubmed","args":{"query":"..."}}],"retrieval_queries":["query1","query2"]}"""

_REASON_SYSTEM = """Answer the surgical question using ONLY the evidence provided below.
Start your answer immediately. No preamble.
Use only facts explicitly stated in the evidence. Do not add, infer, or elaborate.
Do NOT include citations, reference numbers, author names, source labels like (Majumder), (Evidence 6), or page numbers.
Keep under 120 words unless listing multiple items.
Only if the evidence truly does not address the question at all, say "The available documents do not contain sufficient information on this." """


# ── Agent ─────────────────────────────────────────────────────────────────────

class SurgicalAgentLC:

    def __init__(self):
        global _retriever
        # Use llm_backend for embeddings (same backend used to build the index)
        original_llm = _get_llm()
        _retriever = load_retriever(llm=original_llm)
        # Use LangChain ChatOllama for planning and reasoning (prompt templating)
        self.llm = ChatOllama(
            model=OLLAMA_MODEL,
            temperature=0.0,
            num_predict=MAX_TOKENS_ANSWER,
        )

    def _plan(self, question: str) -> dict:
        """Ask the LLM which tools to call."""
        response = self.llm.invoke([
            SystemMessage(content=_PLAN_SYSTEM),
            HumanMessage(content=question),
        ])
        raw = response.content.strip()
        raw = re.sub(r"^```json\s*|^```\s*|```$", "", raw, flags=re.MULTILINE).strip()
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
        # Fallback: always retrieve
        return {"tool_calls": [{"tool": "retrieve_chunks", "args": {"query": question[:80]}}],
                "retrieval_queries": [question[:60]]}

    def _act(self, plan: dict) -> list[str]:
        """Execute tool calls, return list of result strings.
        Also runs retrieve_chunks for all retrieval_queries to maximise recall."""
        results = []
        seen_queries = set()

        # Run retrieve_chunks for each retrieval_query (multi-query retrieval)
        for q in plan.get("retrieval_queries", [])[:3]:
            if q and q not in seen_queries:
                seen_queries.add(q)
                try:
                    result = TOOLS["retrieve_chunks"].invoke({"query": q})
                    results.append(f"[retrieve_chunks]\n{result}")
                except Exception as e:
                    results.append(f"[retrieve_chunks] Error: {e}")

        # Run any other tools (e.g. search_pubmed) from tool_calls
        for call in plan.get("tool_calls", [])[:4]:
            name = call.get("tool", "")
            args = call.get("args", {})
            if name == "retrieve_chunks":
                continue  # already handled above
            if name not in TOOLS:
                continue
            try:
                result = TOOLS[name].invoke(args)
                results.append(f"[{name}]\n{result}")
            except Exception as e:
                results.append(f"[{name}] Error: {e}")

        return results

    def _reason(self, question: str, evidence: list[str]) -> str:
        """Generate a constrained answer from evidence only."""
        evidence_text = "\n\n".join(evidence) if evidence else "No evidence retrieved."
        response = self.llm.invoke([
            SystemMessage(content=_REASON_SYSTEM),
            HumanMessage(
                content=f"[EVIDENCE FROM DOCUMENTS]\n{evidence_text}\n\n[QUESTION]\n{question}\n\nAnswer using only the evidence above:"),
        ])
        answer = response.content.strip()
        # Strip any leaked citations and source labels
        answer = re.sub(r"\s*\[\d+(?:[,;\s]+\d+)*\]", "", answer)
        answer = re.sub(r"\s*\((?:PM\d+|\d+)(?:[,;\s]+(?:PM\d+|\d+))*\)", "", answer)
        answer = re.sub(r"\s*PM\d+", "", answer)
        # Strip source name labels: (Majumder), (Evidence 6), (Surgical Technique)
        answer = re.sub(r"\s*\(Evidence \d+\)", "", answer)
        answer = re.sub(r"\s*\([A-Z][a-zA-Z\s,]+\)", "", answer)
        return answer

    def ask(self, question: str) -> dict:
        t0 = time.time()
        plan = self._plan(question)
        evidence = self._act(plan)
        all_empty = not evidence or all(
            "No relevant evidence" in e or "Error:" in e for e in evidence)
        if all_empty:
            return {"answer": "The available documents do not contain sufficient information on this.",
                    "elapsed": round(time.time() - t0, 1)}
        answer = self._reason(question, evidence)
        return {"answer": answer, "elapsed": round(time.time() - t0, 1)}
