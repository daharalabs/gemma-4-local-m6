"""Compare the client's per-token gaps with llama-server's own timings (S7 #27).

Spawns llama-server with the same flags as the concurrency run (-np 8), makes one warm-up and
five generations of 128 tokens, and prints, for each, the client's median inter-token gap (the
harness drops the first gap) next to the server's ``predicted_per_token_ms`` and ``cache_n``.

    python scripts/check_llamacpp_timings.py [path/to/model.gguf]

Needs the real model and llama-server; it is a local check, not part of CI.
"""

from __future__ import annotations

import statistics as st
import sys

from harness.runtimes.llamacpp_runtime import LlamaCppRuntime

PROMPT = "Explain, in one paragraph, why batch-1 decode is memory-bandwidth bound."
DEFAULT_MODEL = "models/build/E4B-Q4_K_M.gguf"


def main(model: str) -> None:
    rt = LlamaCppRuntime(model_path=model, spawn=True, n_parallel=8)
    try:
        rt.load(model)
        rt.generate(PROMPT, max_tokens=128)  # warm-up
        clients, servers = [], []
        for _ in range(5):
            r = rt.generate(PROMPT, max_tokens=128)
            timings = r.server_timings
            if not timings or "predicted_per_token_ms" not in timings:
                raise SystemExit("the server sent no timings; nothing to compare")
            client = st.median(r.per_token_ms[1:])
            server = timings["predicted_per_token_ms"]
            clients.append(client)
            servers.append(server)
            print(
                f"client median gap {client:.3f} ms | server predicted_per_token_ms "
                f"{server:.3f} | cache_n {timings.get('cache_n')} | tokens {r.generated_tokens}"
            )
        print(
            f"median client {st.median(clients):.3f} ms, "
            f"median server {st.median(servers):.3f} ms"
        )
    finally:
        rt.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL)
