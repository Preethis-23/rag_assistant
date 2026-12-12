from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import api.main as api_main
from ragassist.profiler import (
    load_model_profile,
    recommend_profile_from_metrics,
    save_model_profile,
    select_stop_tokens,
)


def test_select_stop_tokens_per_family() -> None:
    assert "<|eot_id|>" in select_stop_tokens("llama", "llama3.2:3b")
    assert "<end_of_turn>" in select_stop_tokens("gemma", "gemma2:2b")
    assert "</s>" in select_stop_tokens("mistral", "mistral:7b")
    assert "<|im_end|>" in select_stop_tokens("qwen2", "qwen2.5:3b")


def test_recommend_profile_tiers() -> None:
    fast = recommend_profile_from_metrics(
        model="llama3.2:1b",
        family="llama",
        parameter_size="1B",
        quantization="Q4_K_M",
        tok_per_sec=28.5,
        gpu_percent=100,
    )
    assert fast.tier == "fast"
    assert fast.num_ctx == 4096
    assert fast.max_context_chars == 10000

    balanced = recommend_profile_from_metrics(
        model="qwen2.5:3b",
        family="qwen2",
        parameter_size="3B",
        quantization="Q4_K_M",
        tok_per_sec=7.2,
        gpu_percent=100,
    )
    assert balanced.tier == "balanced"
    assert balanced.num_ctx == 2048

    compact = recommend_profile_from_metrics(
        model="mistral:7b",
        family="mistral",
        parameter_size="7B",
        quantization="Q4_0",
        tok_per_sec=3.1,
        gpu_percent=40,
    )
    assert compact.tier == "compact"
    assert compact.num_ctx == 1536
    assert compact.rerank_top_k == 4


def test_save_and_load_model_profile(tmp_path: Path) -> None:
    prof = recommend_profile_from_metrics(
        model="qwen2.5:3b",
        family="qwen2",
        parameter_size="3B",
        quantization="Q4_K_M",
        tok_per_sec=8.4,
        gpu_percent=100,
    )
    save_model_profile(tmp_path, prof)
    assert load_model_profile(tmp_path, "qwen2.5:3b") == prof
    assert load_model_profile(tmp_path, "other-model:7b") is None


def test_models_endpoints_mocked(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RAGASSIST_APP_DIR", str(tmp_path))
    monkeypatch.setattr(api_main, "_init_engine", lambda: None)
    monkeypatch.setattr(api_main, "list_local_models", lambda _url: ["qwen2.5:3b", "llama3.2:3b"])

    prof = recommend_profile_from_metrics(
        model="llama3.2:3b",
        family="llama",
        parameter_size="3B",
        quantization="Q4_K_M",
        tok_per_sec=18.0,
        gpu_percent=100,
    )
    monkeypatch.setattr(api_main, "profile_local_model", lambda **_kwargs: prof)

    with TestClient(api_main.app) as client:
        r_list = client.get("/api/v1/models")
        assert r_list.status_code == 200
        assert "llama3.2:3b" in r_list.json()["installed_models"]

        r_prof = client.post("/api/v1/models/profile", json={"model": "llama3.2:3b"})
        assert r_prof.status_code == 200
        body = r_prof.json()
        assert body["tier"] == "fast"
        assert body["num_ctx"] == 4096
        assert load_model_profile(tmp_path, "llama3.2:3b") is not None
