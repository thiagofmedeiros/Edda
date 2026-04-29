"""
llm_backend.py -- Unified LLM backend with text generation, VLM, and embeddings.

Ollama backend supports:
  - generate()         text generation (mistral, llama3, etc.)
  - describe_image()   vision/VLM (llava:13b)
  - embed()            dense embeddings (nomic-embed-text)

llama.cpp backend supports:
  - generate() + stream()
  - embed() via llama-cpp-python sentence embedding
"""
import base64
import json
import re
import sys
from typing import Generator

from config import (
    BACKEND, OLLAMA_HOST, OLLAMA_MODEL, OLLAMA_VLM, OLLAMA_EMBED,
    LLAMACPP_MODEL_PATH, LLAMACPP_N_GPU_LAYERS, LLAMACPP_N_CTX,
    TEMPERATURE_CLASSIFY, TEMPERATURE_ANSWER,
    MAX_TOKENS_CLASSIFY, MAX_TOKENS_ANSWER, MAX_TOKENS_VLM,
)


class LLMBackend:
    def generate(self, prompt: str, max_tokens: int = MAX_TOKENS_ANSWER,
                 temperature: float = TEMPERATURE_ANSWER,
                 stop: list[str] | None = None) -> str:
        raise NotImplementedError

    def generate_json(self, prompt: str, max_tokens: int = MAX_TOKENS_CLASSIFY,
                      temperature: float = TEMPERATURE_CLASSIFY) -> dict:
        for attempt in range(3):
            extra = "\n\nREPLY ONLY WITH VALID JSON. No markdown, no prose." if attempt else ""
            raw = self.generate(prompt + extra, max_tokens, temperature, stop=["```"]).strip()
            raw = re.sub(r"^```json\s*|^```\s*|```$", "", raw, flags=re.MULTILINE).strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group())
                except json.JSONDecodeError:
                    pass
        return {}

    def stream(self, prompt: str, max_tokens: int = MAX_TOKENS_ANSWER,
               temperature: float = TEMPERATURE_ANSWER) -> Generator[str, None, None]:
        yield self.generate(prompt, max_tokens, temperature)

    def describe_image(self, image_b64: str, prompt: str) -> str:
        raise NotImplementedError("This backend does not support image description")

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("This backend does not support embeddings")


# ---- Ollama -----------------------------------------------------------------

class OllamaBackend(LLMBackend):
    """
    Requires:
      ollama serve
      ollama pull mistral:7b-instruct-q4_K_M
      ollama pull llava:13b-v1.6-q4_K_M      (for VLM)
      ollama pull nomic-embed-text             (for embeddings)
    """

    def __init__(self):
        try:
            import ollama as _o
            self._o = _o
        except ImportError:
            sys.exit("Missing: pip install ollama")
        self.model = OLLAMA_MODEL
        self.vlm_model = OLLAMA_VLM
        self.emb_model = OLLAMA_EMBED
        self._ping()

    def _ping(self):
        import urllib.request
        try:
            urllib.request.urlopen(OLLAMA_HOST + "/api/tags", timeout=3)
        except Exception:
            sys.exit(
                f"Cannot reach Ollama at {OLLAMA_HOST}\n"
                "  Start: ollama serve\n"
                f"  Pull:  ollama pull {OLLAMA_MODEL}"
            )

    def generate(self, prompt: str, max_tokens: int = MAX_TOKENS_ANSWER,
                 temperature: float = TEMPERATURE_ANSWER,
                 stop: list[str] | None = None) -> str:
        opts = {"temperature": temperature, "num_predict": max_tokens}
        if stop:
            opts["stop"] = stop
        r = self._o.generate(model=self.model, prompt=prompt, options=opts, stream=False)
        return r["response"].strip()

    def stream(self, prompt: str, max_tokens: int = MAX_TOKENS_ANSWER,
               temperature: float = TEMPERATURE_ANSWER) -> Generator[str, None, None]:
        opts = {"temperature": temperature, "num_predict": max_tokens}
        for chunk in self._o.generate(model=self.model, prompt=prompt,
                                      options=opts, stream=True):
            yield chunk.get("response", "")

    def describe_image(self, image_b64: str, prompt: str) -> str:
        """Send image to LLaVA via Ollama."""
        opts = {"temperature": 0.1, "num_predict": MAX_TOKENS_VLM}
        r = self._o.generate(
            model=self.vlm_model,
            prompt=prompt,
            images=[image_b64],
            options=opts,
            stream=False,
        )
        return r["response"].strip()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Batch embed texts using nomic-embed-text."""
        results = []
        for text in texts:
            r = self._o.embeddings(model=self.emb_model, prompt=text)
            results.append(r["embedding"])
        return results


# ---- llama.cpp --------------------------------------------------------------

class LlamaCppBackend(LLMBackend):
    """
    Install CUDA build:
      CMAKE_ARGS="-DLLAMA_CUDA=on" pip install llama-cpp-python
    Download GGUF:
      https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF
    """

    def __init__(self):
        try:
            from llama_cpp import Llama
        except ImportError:
            sys.exit('Install: CMAKE_ARGS="-DLLAMA_CUDA=on" pip install llama-cpp-python')
        if not LLAMACPP_MODEL_PATH.exists():
            sys.exit(f"Model not found: {LLAMACPP_MODEL_PATH}")
        print(f"Loading {LLAMACPP_MODEL_PATH.name} ...")
        self._llm = Llama(
            model_path=str(LLAMACPP_MODEL_PATH),
            n_gpu_layers=LLAMACPP_N_GPU_LAYERS,
            n_ctx=LLAMACPP_N_CTX,
            embedding=True,  # enable embedding extraction
            verbose=False,
        )
        print("Model loaded.")
        # Note: llama.cpp does not support vision models in this configuration.
        # Set vlm_model to None to signal describe_image is unavailable.
        self.vlm_model = None

    def generate(self, prompt: str, max_tokens: int = MAX_TOKENS_ANSWER,
                 temperature: float = TEMPERATURE_ANSWER,
                 stop: list[str] | None = None) -> str:
        out = self._llm(prompt, max_tokens=max_tokens, temperature=temperature,
                        stop=stop or ["</s>", "[INST]"], echo=False)
        return out["choices"][0]["text"].strip()

    def stream(self, prompt: str, max_tokens: int = MAX_TOKENS_ANSWER,
               temperature: float = TEMPERATURE_ANSWER) -> Generator[str, None, None]:
        for chunk in self._llm(prompt, max_tokens=max_tokens, temperature=temperature,
                               stop=["</s>", "[INST]"], echo=False, stream=True):
            yield chunk["choices"][0]["text"]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._llm.create_embedding(t)["data"][0]["embedding"] for t in texts]


# ---- Factory ----------------------------------------------------------------

_singleton: LLMBackend | None = None


def get_llm() -> LLMBackend:
    global _singleton
    if _singleton is None:
        if BACKEND == "ollama":
            _singleton = OllamaBackend()
        elif BACKEND == "llama_cpp":
            _singleton = LlamaCppBackend()
        else:
            sys.exit(f"Unknown BACKEND: {BACKEND}")
    return _singleton
