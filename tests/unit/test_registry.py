"""The registry must match FACTS §1. If these drift, a downstream surface could quote
a wrong parameter count or context length, so the test pins them here."""

from __future__ import annotations

from models import get_variant, load_registry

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


def test_only_moe_id_is_marked_verified():
    # Honesty: only google/gemma-4-26B-A4B is citation-verified (FACTS [C2]).
    reg = load_registry()
    assert reg["variants"]["26B-A4B"]["verified"] is True
    for name, spec in reg["variants"].items():
        if name != "26B-A4B":
            assert spec["verified"] is False, (
                f"{name} should be marked unverified until confirmed on HF"
            )


def test_bytes_per_param_ladder():
    reg = load_registry()
    assert reg["bytes_per_param"]["full"] == 2
    assert reg["bytes_per_param"]["eight_bit"] == 1
    assert reg["bytes_per_param"]["four_bit"] == 0.5
