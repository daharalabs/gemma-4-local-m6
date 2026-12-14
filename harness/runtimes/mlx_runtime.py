"""The Apple Silicon path: load and generate with mlx-lm.

MLX runs on the Mac's unified memory, so the GPU reads model weights at the full
memory bandwidth with no host-to-device copy (FACTS §4). This backend loads a model
(an MLX-quantized directory built by ``quantize/mlx_convert.py``, or a plain HF
directory MLX can convert on the fly) and times each generated token as it arrives.

Requires the ``mlx`` extra: ``pip install -e '.[mlx]'`` on macOS arm64. [C11][C12]
"""

from __future__ import annotations

import time

from .base import GenerationResult, Runtime


class MLXRuntime(Runtime):
    """mlx-lm backend. Per-token timings are taken from ``stream_generate``."""

    name = "mlx-lm"

    def __init__(self) -> None:
        super().__init__()
        self._model = None
        self._tokenizer = None

    def version(self) -> str:
        """The resolved mlx-lm version, for the reproducibility envelope."""
        try:
            from importlib.metadata import version

            return version("mlx-lm")
        except Exception:  # mlx-lm not installed (or its metadata unreadable)
            return "unknown"

    def _load(self, model_path: str, **kwargs) -> None:
        from mlx_lm import load  # imported lazily so non-Mac machines can skip it

        self._model, self._tokenizer = load(model_path)

    def _format_prompt(self, prompt: str) -> str:
        """Apply the model's chat template when it has one, else use the raw prompt."""
        tok = self._tokenizer
        template = getattr(tok, "chat_template", None)
        if template:
            messages = [{"role": "user", "content": prompt}]
            return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return prompt

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
    ) -> GenerationResult:
        if not self._loaded:
            raise RuntimeError("call load() before generate()")

        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        text = self._format_prompt(prompt)
        prompt_ids = self._tokenizer.encode(text)
        sampler = make_sampler(temp=temperature)

        per_token_ms: list[float] = []
        pieces: list[str] = []
        last = time.perf_counter()
        for response in stream_generate(
            self._model,
            self._tokenizer,
            text,
            max_tokens=max_tokens,
            sampler=sampler,
        ):
            now = time.perf_counter()
            per_token_ms.append((now - last) * 1000.0)
            last = now
            pieces.append(response.text)

        return GenerationResult(
            text="".join(pieces),
            prompt_tokens=len(prompt_ids),
            generated_tokens=len(per_token_ms),
            per_token_ms=per_token_ms,
        )
