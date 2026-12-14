"""The registry must match FACTS §1. If these drift, a downstream surface could quote
a wrong parameter count or context length, so the test pins them here."""

from __future__ import annotations

from harness.references import CHIPS, REFERENCE_CHIP, REFERENCE_UNIFIED_MEMORY_GB
from models import get_variant, load_registry, reference_bandwidth_gb_s

# FACTS §1, the Gemma 4 lineup. (variant -> total params B, context tokens, modalities)
FACTS_TABLE = {
    "E2B": (5.1, 128000, {"text", "image", "audio"}),
    "E4B": (8.0, 128000, {"text", "image", "audio"}),
    "12B": (11.95, 256000, {"text", "image", "audio"}),
    "26B-A4B": (25.2, 256000, {"text", "image"}),
    "31B": (30.7, 256000, {"text", "image"}),
}


def test_all_five_variants_present():
    reg = load_registry()
    assert set(reg["variants"]) == set(FACTS_TABLE)


def test_params_context_modalities_match_facts():
    for name, (params, context, modalities) in FACTS_TABLE.items():
        spec = get_variant(name)
        assert spec["params_total_b"] == params, f"{name} params"
        assert spec["context"] == context, f"{name} context"
        assert set(spec["modalities"]) == modalities, f"{name} modalities"


def test_moe_variant_expert_config_matches_facts():
    # FACTS §1 [C2]: 8 active of 128 experts + 1 shared, 30 layers, window 1024, vocab 262K.
    spec = get_variant("26B-A4B")
    assert spec["kind"] == "moe"
    assert spec["experts_total"] == 128
    assert spec["experts_active"] == 8
    assert spec["shared_experts"] == 1
    assert spec["n_layers"] == 30
    assert spec["sliding_window"] == 1024
    assert spec["vocab_size"] == 262000
    assert spec["active_params_b"] == 3.8


def test_every_verified_id_is_cited_in_facts():
    # Honesty: verified: true needs a hub read cited in a FACTS [C2] or [C22] line.
    import re
    from pathlib import Path

    facts = (Path(__file__).parents[2] / "FACTS.md").read_text(encoding="utf-8")
    cited = "\n".join(re.findall(r"^- \[C22?\] .*$", facts, flags=re.M))
    c22 = re.search(r"^- \[C22\] .*$", facts, flags=re.M)
    assert c22 and "gated=False" in c22.group(0), "FACTS [C22] must record the gated state"
    for name, spec in load_registry()["variants"].items():
        if spec["verified"]:
            assert spec["repo_id"] in cited, f"{name}: {spec['repo_id']} not cited in [C2]/[C22]"


def test_bytes_per_param_ladder():
    reg = load_registry()
    assert reg["bytes_per_param"]["full"] == 2
    assert reg["bytes_per_param"]["eight_bit"] == 1
    assert reg["bytes_per_param"]["four_bit"] == 0.5


def test_reference_machine_is_m6_32gb_170():
    # FACTS §4 [C21]: M6, 24/32 GB = 170 GB/s. This machine has 32 GB.
    ref = load_registry()["reference_machine"]
    assert "M6" in ref["name"] and "32GB" in ref["name"]
    assert ref["unified_memory_gb"] == REFERENCE_UNIFIED_MEMORY_GB == 32
    assert ref["memory_bandwidth_gb_s"] == reference_bandwidth_gb_s() == 170
    assert "M6" in REFERENCE_CHIP and CHIPS[REFERENCE_CHIP].memory_bandwidth_gb_s == 170


def test_fits_in_32gb_weights_only_matches_facts_6():
    # FACTS §6, weights only on 32 GB: BF16 12B (~24 GB) is tight but listed; 26B A4B 8-bit
    # (~25 GB) is tight but listed; 31B 8-bit (~31 GB) does not fit; E4B fits at every rung.
    fits = load_registry()["fits_in_32gb_weights_only"]
    assert fits == {
        "E2B": ["full", "eight_bit", "four_bit"],
        "E4B": ["full", "eight_bit", "four_bit"],
        "12B": ["full", "eight_bit", "four_bit"],
        "26B-A4B": ["eight_bit", "four_bit"],
        "31B": ["four_bit"],
    }
