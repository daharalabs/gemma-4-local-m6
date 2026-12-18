"""The portable path: drive llama.cpp / GGUF through a llama-server.

llama.cpp runs the GGUF quantized file (Q8_0, Q4_K_M) built by
``quantize/gguf_convert.py``. This backend talks to a ``llama-server`` over HTTP and
times each token as it streams back, so TPOT and TTFT are measured the same way as on
the MLX path. It can attach to a server you already have running, or spawn one for you.

Two timing notes, stated plainly:

- Per-token gaps are taken from the arrival time of each streamed chunk on this
  client, so a slow network hop would show up as latency. Point ``LLAMA_SERVER_URL``
  at ``127.0.0.1`` for a real local measurement.
- Cold start (weights off disk into memory) is only meaningful when this backend
  spawns the server itself. When it attaches to an already-running server the weights
  are already resident, so cold start is reported as ``None``, not a misleadingly
  small number.
"""

from __future__ import annotations

import json
import os
import subprocess
import time

import requests

from .base import GenerationResult, Runtime


class LlamaCppRuntime(Runtime):
    """llama.cpp / GGUF backend over the llama-server HTTP API."""

    name = "llama.cpp"

    def __init__(
        self,
        server_url: str | None = None,
        model_path: str | None = None,
        llama_cpp_dir: str | None = None,
        spawn: bool = False,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        port: int = 8080,
        n_parallel: int | None = None,
    ) -> None:
        super().__init__()
        self.server_url = (server_url or os.environ.get("LLAMA_SERVER_URL") or f"http://127.0.0.1:{port}").rstrip("/")
        self.model_path = model_path
        self.llama_cpp_dir = llama_cpp_dir or os.environ.get("LLAMA_CPP_DIR", "")
        self.spawn = spawn
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.port = port
        # Slots a spawned server runs (-np). ``n_ctx`` stays the context PER slot: llama-server
        # divides -c between its slots, so -c is scaled. None leaves the server's own default.
        self.n_parallel = n_parallel
        self._proc: subprocess.Popen | None = None
        self._attached = False

    def _bin(self, name: str) -> str:
        """Resolve a llama.cpp binary, preferring LLAMA_CPP_DIR, else PATH."""
        if self.llama_cpp_dir:
            candidate = os.path.join(self.llama_cpp_dir, name)
            if os.path.exists(candidate):
                return candidate
        return name  # rely on PATH

    def version(self) -> str:
        """The llama.cpp build number and commit, e.g. 'version: 3062 (a1b2c3d)'.

        Read from the binary so the reproducibility envelope carries the real build.
        """
        try:
            out = subprocess.run(
                [self._bin("llama-server"), "--version"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            blob = (out.stderr or "") + (out.stdout or "")
            for line in blob.splitlines():
                if "version" in line.lower():
                    return line.strip()
            return blob.strip().splitlines()[0] if blob.strip() else "unknown"
        except Exception:  # binary not installed or not runnable
            return "unknown"

    def _health_ok(self) -> bool:
        try:
            r = requests.get(f"{self.server_url}/health", timeout=2)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def total_slots(self) -> int | None:
        """The server's slot count from ``GET /props`` (``total_slots``); None if it says nothing.

        Best-effort: a missing endpoint, a build without the field or any HTTP error is None,
        never a guess.
        """
        try:
            r = requests.get(f"{self.server_url}/props", timeout=5)
            r.raise_for_status()
            slots = r.json().get("total_slots")
        except (requests.RequestException, ValueError, AttributeError):
            return None
        valid = isinstance(slots, int) and not isinstance(slots, bool) and slots > 0
        return slots if valid else None

    def _payload(self, prompt: str, max_tokens: int, temperature: float, stream: bool) -> dict:
        payload = {
            "model": "gemma-4-local",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
            # TTFT must be a real prefill, not a prompt-cache hit from the warm-up generation.
            "cache_prompt": False,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    def cache_check(self, prompt: str) -> dict:
        """Does the server honour ``cache_prompt: false``? Send one request twice and look.

        Both are non-streaming, one token, ``cache_prompt: false``. ``bypassed`` is True only
        when both replies carry a ``timings`` object and the second reports ``cache_n == 0``,
        False when it reports a cache hit, and None (unknown) when the server gave no
        ``timings`` or failed: absence of evidence is never reported as a bypass.
        """
        out: dict = {
            "first_cache_n": None, "second_cache_n": None, "second_prompt_n": None,
            "bypassed": None,
        }
        try:
            timings = []
            for _ in range(2):
                resp = requests.post(
                    f"{self.server_url}/v1/chat/completions",
                    json=self._payload(prompt, 1, 0.0, stream=False),
                    timeout=600,
                )
                resp.raise_for_status()
                body = resp.json()
                timings.append(body.get("timings") if isinstance(body, dict) else None)
        except (requests.RequestException, ValueError) as exc:
            return {**out, "error": type(exc).__name__}
        first, second = timings
        if isinstance(first, dict) and isinstance(second, dict):
            out["first_cache_n"] = first.get("cache_n")
            out["second_cache_n"] = second.get("cache_n")
            out["second_prompt_n"] = second.get("prompt_n")
            if isinstance(out["second_cache_n"], int):
                out["bypassed"] = out["second_cache_n"] == 0
        return out

    def _load(self, model_path: str, **kwargs) -> None:
        model_path = model_path or self.model_path
        if not self.spawn:
            self._attached = True
            if not self._health_ok():
                raise RuntimeError(
                    f"no llama-server at {self.server_url}. Start one "
                    f"(make serve-gguf GGUF=<file.gguf>) or pass spawn=True."
                )
            return

        if not model_path:
            raise RuntimeError("spawn=True needs a model_path to a .gguf file")
        cmd = [
            self._bin("llama-server"),
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.n_ctx * (self.n_parallel or 1)),
            "-ngl", str(self.n_gpu_layers),
        ]
        if self.n_parallel:
            cmd += ["-np", str(self.n_parallel)]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Poll health so base.load() times the real weights-into-memory cold start.
        deadline = time.perf_counter() + 300
        while time.perf_counter() < deadline:
            if self._health_ok():
                return
            if self._proc.poll() is not None:
                raise RuntimeError("llama-server exited before becoming healthy")
            time.sleep(0.25)
        raise RuntimeError("llama-server did not become healthy within 300s")

    @property
    def cold_start_seconds(self) -> float | None:
        # Attaching to an existing server does not measure a cold start.
        return None if self._attached else self._cold_start_s

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
    ) -> GenerationResult:
        if not self._loaded:
            raise RuntimeError("call load() before generate()")

        payload = self._payload(prompt, max_tokens, temperature, stream=True)
        per_token_ms: list[float] = []
        pieces: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        server_timings: dict | None = None

        last = time.perf_counter()
        with requests.post(
            f"{self.server_url}/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=600,
        ) as resp:
            resp.raise_for_status()
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                data = raw[len("data:"):].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if isinstance(chunk.get("timings"), dict):
                    server_timings = chunk["timings"]
                usage = chunk.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    completion_tokens = usage.get("completion_tokens", completion_tokens)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                # llama-server streams a Gemma 4 generation as "reasoning_content" deltas, with
                # "content" only after it; every streamed token is decode work, so count both.
                content = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if content:
                    now = time.perf_counter()
                    per_token_ms.append((now - last) * 1000.0)
                    last = now
                    pieces.append(content)

        return GenerationResult(
            text="".join(pieces),
            prompt_tokens=prompt_tokens,
            generated_tokens=completion_tokens or len(per_token_ms),
            per_token_ms=per_token_ms,
            server_timings=server_timings,
        )

    def memory_pids(self) -> list[int]:
        proc = self._proc
        return [proc.pid] if proc is not None and proc.poll() is None else []

    def close(self) -> None:
        proc, self._proc = self._proc, None  # clear first: close() is idempotent
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
