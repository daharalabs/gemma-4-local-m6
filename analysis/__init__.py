"""Analysis over the harness output.

- ``when_local_wins`` reads results.json and prints the three-way verdict from FACTS §10
  (latency, privacy, cost).
- ``plots`` draws the charts (ms/token vs quant, tokens/sec vs bandwidth, cost crossover)
  from measured results.json files.
"""
