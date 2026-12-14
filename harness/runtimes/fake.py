"""A deterministic runtime for tests that must run without a GPU.

The timings it returns are synthetic test inputs. They are not measurements and must
never be written into ``results/`` or quoted as evidence (``bench.main`` enforces the
first for ``--runtime fake``).
"""

from __future__ import annotations

from collections.abc import Sequence

from .base import GenerationResult, Runtime


class FakeRuntime(Runtime):
    name = "fake"

    def __init__(
        self,
        per_token_ms: Sequence[float] = (40.0, 10.0, 10.0, 10.0, 10.0),
        text: str = "fake output",
        fail_on_load: bool = False,
    ) -> None:
        super().__init__()
        self._per_token_ms = list(per_token_ms)
        self._text = text
        self._fail_on_load = fail_on_load
        self.loaded_path: str | None = None
        self.generate_calls = 0
        self.closed = False

    def version(self) -> str:
        return "fake-1.0"  # never "unknown": Env.validate would refuse the report

    def _load(self, model_path: str, **kwargs) -> None:
        if self._fail_on_load:
            raise RuntimeError("fake runtime configured to fail on load")
        self.loaded_path = model_path

    def generate(
        self, prompt: str, max_tokens: int = 128, temperature: float = 0.0
    ) -> GenerationResult:
        if not self._loaded:
            raise RuntimeError("call load() before generate()")
        self.generate_calls += 1
        # At most max_tokens timings, fewer when the configured list is shorter.
        timings = self._per_token_ms[: max(max_tokens, 0)]
        return GenerationResult(
            text=self._text if timings else "",
            prompt_tokens=len(prompt.split()),
            generated_tokens=len(timings),
            per_token_ms=timings,
        )

    def close(self) -> None:
        self.closed = True
        self._loaded = False
