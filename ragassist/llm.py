from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str
    model: str
    timeout: int = 120
    temperature: float = 0.1
    max_tokens: int = 512
    num_ctx: int = 2048
    stop_tokens: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>", "USER:", "ASSISTANT:")


class OllamaLlm:
    """LLM backend that calls a local Ollama server via its REST API.

    GPU offloading is fully managed by Ollama — do NOT pass num_gpu or
    similar overrides through options; they can override Ollama's own
    auto-detected GPU layer count and force CPU fallback.

    Required: Ollama must be running (`ollama serve`) before the app starts.
    """

    def __init__(self, cfg: OllamaConfig) -> None:
        self.cfg = cfg
        # last_usage carries prompt_tokens, completion_tokens, total_tokens,
        # AND tok_per_sec (computed from Ollama's eval_duration, not wall time).
        self.last_usage: dict[str, float | int] | None = None
        self.last_duration_seconds: float | None = None
        self._chat_url = f"{cfg.base_url.rstrip('/')}/api/chat"

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def health_check(self) -> tuple[bool, str]:
        """Return (ok, message). Verifies Ollama is reachable and model exists."""
        try:
            url = f"{self.cfg.base_url.rstrip('/')}/api/tags"
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            if not any(self.cfg.model in m for m in models):
                available = ", ".join(models) if models else "none"
                return False, f"Model '{self.cfg.model}' not found. Available: {available}"
            return True, f"Ollama reachable — model '{self.cfg.model}' ready"
        except urllib.error.URLError as e:
            return False, f"Ollama not reachable at {self.cfg.base_url}: {e.reason}"
        except Exception as e:
            return False, f"Ollama health check failed: {e}"

    # ------------------------------------------------------------------
    # GPU processor check
    # ------------------------------------------------------------------

    def get_processor_info(self) -> str | None:
        """Return the PROCESSOR field from `ollama ps` for the current model via /api/ps."""
        try:
            url = f"{self.cfg.base_url.rstrip('/')}/api/ps"
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for m in data.get("models", []):
                if self.cfg.model in m.get("name", ""):
                    return m.get("details", {}).get("processor") or m.get("processor")
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _build_payload(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int | None,
        stream: bool,
    ) -> bytes:
        effective_max = max_tokens or self.cfg.max_tokens
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        if user:
            messages.append({"role": "user", "content": user})

        return json.dumps(
            {
                "model": self.cfg.model,
                "messages": messages,
                "stream": stream,
                "options": {
                    "temperature": self.cfg.temperature,
                    "num_predict": effective_max,
                    "repeat_penalty": 1.15,
                    # NOTE ON SPEED: qwen2.5-coder:7b Q4_K_M is 5.0 GB which
                    # leaves only ~1 GB headroom on a 6 GB card. Ollama will pin
                    # ~16% of layers to CPU because of WDDM (Windows desktop) VRAM overhead.
                    # Setting num_ctx=2048 ensures the prompt fits without context shifting
                    # (which triggers slow CPU prompt re-evaluations).
                    "num_ctx": self.cfg.num_ctx,
                    # Do NOT set num_gpu — Ollama auto-manages the GPU split.
                    "stop": list(self.cfg.stop_tokens),
                },
            }
        ).encode("utf-8")

    def _record_usage(self, data: dict) -> None:
        eval_count = data.get("eval_count")
        prompt_eval_count = data.get("prompt_eval_count")
        eval_duration_ns = data.get("eval_duration")

        if eval_count is not None:
            total = (prompt_eval_count or 0) + eval_count
            if eval_duration_ns and eval_duration_ns > 0:
                tok_per_sec = eval_count / (eval_duration_ns / 1_000_000_000)
            else:
                tok_per_sec = None
            self.last_usage = {
                "prompt_tokens": int(prompt_eval_count or 0),
                "completion_tokens": int(eval_count),
                "total_tokens": int(total),
                "tok_per_sec": round(tok_per_sec, 1) if tok_per_sec else None,
            }
        else:
            self.last_usage = None

    def generate(self, *, system: str, user: str, max_tokens: int | None = None) -> str:
        """Send a chat request to Ollama and return the assistant reply.

        Speed note: num_ctx is kept at 2048 so the KV cache fits fully in
        VRAM on a 6 GB RTX 3050. Do NOT set num_gpu here — Ollama auto-detects
        the optimal GPU layer split; overriding it can force CPU execution.
        """
        payload = self._build_payload(system=system, user=user, max_tokens=max_tokens, stream=False)
        req = urllib.request.Request(
            self._chat_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Ollama request failed — is Ollama running? ({e.reason})"
            ) from e

        self.last_duration_seconds = time.monotonic() - t0

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Ollama returned invalid JSON: {e}") from e

        self._record_usage(data)

        try:
            return data["message"]["content"]
        except (KeyError, TypeError):
            return str(data.get("response", ""))

    def stream_generate(self, *, system: str, user: str, max_tokens: int | None = None) -> Iterator[str]:
        """Stream assistant reply tokens from Ollama's /api/chat endpoint."""
        payload = self._build_payload(system=system, user=user, max_tokens=max_tokens, stream=True)
        req = urllib.request.Request(
            self._chat_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        self.last_usage = None
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        self.last_duration_seconds = time.monotonic() - t0
                        self._record_usage(chunk)
                        break
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Ollama stream failed — is Ollama running? ({e.reason})"
            ) from e
        finally:
            if self.last_duration_seconds is None:
                self.last_duration_seconds = time.monotonic() - t0
