# gemma-4-local — the key commands, in one place.
# Every target is a thin wrapper over a module or script, so the README, the website
# reproduce block, and this Makefile cannot drift apart.

VARIANT ?= E4B
TARGET  ?= mlx
RUNTIME ?= mlx
QUANT   ?= four_bit
DETAIL  ?=
GGUF_DETAIL ?=
REQUIRE_QUIET ?= --require-quiet
MODEL   ?= ./models/build/$(VARIANT)-mlx-int4
ITERS   ?= 5
MAXTOK  ?= 128
OUT     ?=
RESULT  ?= results/m6-32gb/$(VARIANT)-$(RUNTIME)-int4.json
# Cost inputs have NO defaults: pass your own, each with where it comes from. Plain `=` (not
# `?=`) so a stray RATE or COST in the environment can never reach a result file.
RATE =
COST =
CURRENCY =
RATE_SOURCE =
COST_SOURCE =
UNITS_PER_USD =
UNITS_PER_USD_SOURCE =
GGUF    ?= ./models/build/$(VARIANT)-Q4_K_M.gguf

.PHONY: help install install-mlx install-export download ladder bench smoke serve-gguf \
        concurrency cost plots verdict test lint clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:  ## Install the core package plus dev + analysis extras
	pip install -e '.[analysis,dev]'

install-mlx:  ## Add the Apple Silicon runtime (macOS arm64)
	pip install -e '.[mlx]'

install-export:  ## Add the BF16 load + AWQ/GPTQ export recipes (CUDA machine)
	pip install -e '.[export]'

download:  ## Download a variant from Hugging Face (token optional)
	python -m models.download --variant $(VARIANT)

ladder:  ## Build every rung (full/eight_bit/four_bit) of VARIANT for TARGET
	python -m quantize.ladder --variant $(VARIANT) --target $(TARGET) --rungs all

bench:  ## Benchmark one built model: TPOT, TTFT, cold start, tokens/sec -> results.json
	python -m harness.bench --model $(MODEL) --variant $(VARIANT) --runtime $(RUNTIME) \
		--quant $(QUANT) $(if $(DETAIL),--quant-detail $(DETAIL)) --iters $(ITERS) --max-tokens $(MAXTOK) \
		$(REQUIRE_QUIET) $(if $(OUT),--out $(OUT))

smoke:  ## 30-second sanity: tests + roofline + cost math (+ tiny bench if SMOKE_MODEL set)
	bash scripts/smoke.sh

serve-gguf:  ## Start a llama-server for the GGUF path (set GGUF=...; PARALLEL=N adds N slots of 4096 context each)
	$${LLAMA_CPP_DIR:+$$LLAMA_CPP_DIR/}llama-server -m $(GGUF) --host 127.0.0.1 --port 8080 -c $$((4096 * $(or $(PARALLEL),1))) -ngl -1 $(if $(PARALLEL),-np $(PARALLEL))

concurrency:  ## Ramp concurrency against a running llama-server (PARALLEL=<its -np>, SERVER_PID=<its pid> to sample it)
	python -m harness.bench --model $(GGUF) --variant $(VARIANT) --runtime llamacpp \
		--quant $(QUANT) $(if $(GGUF_DETAIL),--quant-detail $(GGUF_DETAIL)) --concurrency --budget-ms 50 \
		$(REQUIRE_QUIET) $(if $(SERVER_PID),--server-pid $(SERVER_PID)) $(if $(PARALLEL),--parallel $(PARALLEL))

# sq: single-quote a value for the shell. $(value ..) keeps a `$` in it from being eaten by make,
# and '\'' keeps an apostrophe from ending the quote.
sq = '$(subst ','\'',$(1))'

cost:  ## Cost crossover (TPS WATTS RATE COST CURRENCY RATE_SOURCE COST_SOURCE; non-USD also UNITS_PER_USD UNITS_PER_USD_SOURCE)
	python -m harness.cost --tokens-per-sec $(TPS) --power-watts $(WATTS) \
		$(if $(value RATE),--electricity-rate $(call sq,$(value RATE))) \
		$(if $(value COST),--machine-cost $(call sq,$(value COST))) \
		$(if $(value CURRENCY),--currency $(call sq,$(value CURRENCY))) \
		$(if $(value RATE_SOURCE),--electricity-rate-source $(call sq,$(value RATE_SOURCE))) \
		$(if $(value COST_SOURCE),--machine-cost-source $(call sq,$(value COST_SOURCE))) \
		$(if $(value UNITS_PER_USD),--units-per-usd $(call sq,$(value UNITS_PER_USD))) \
		$(if $(value UNITS_PER_USD_SOURCE),--units-per-usd-source $(call sq,$(value UNITS_PER_USD_SOURCE)))

plots:  ## Draw the charts from measured results.json files
	python -m analysis.plots 'results/m6-32gb/*.json' --out-dir analysis

verdict:  ## Print the latency / privacy / cost verdict for a results.json
	python -m analysis.when_local_wins --results $(RESULT)

test:  ## Run the test suite (registry, memory math, report envelope, roofline/cost)
	pytest

lint:  ## Static checks
	ruff check harness quantize analysis models tests

clean:  ## Remove caches and build artifacts (keeps downloaded weights and results)
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
