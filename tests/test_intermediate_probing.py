"""
Unit tests for Intermediate Layer Probing and leak-free training pipeline.
Runs fast in <2s on CPU using synthetic hidden states and mock CausalLM modules.
"""

from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.signals.intermediate_probing import (
    compute_geometry_metrics,
    compute_logit_lens_metrics,
    extract_single_intermediate_features,
    get_intermediate_layer_indices,
    get_intermediate_scalar_feature_names,
    resolve_model_components,
)
from src.training.intermediate_models import (
    fit_and_extract_probe_features,
    get_intermediate_saved_model_dir,
    score_with_probe_bundle,
    select_diverse_intermediate_layers,
    sweep_intermediate_layers,
)
from src.utils.model_registry import get_saved_model_dir


class _MockConfig:
    num_hidden_layers = 8


class _MockRMSNorm(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 0.5


class _MockInnerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = _MockRMSNorm()


class _MockOutput:
    def __init__(self, logits: torch.Tensor, hidden_states: tuple):
        self.logits = logits
        self.hidden_states = hidden_states


class _MockCausalLM(nn.Module):
    def __init__(self, num_layers: int = 8, hidden_dim: int = 16, vocab_size: int = 32):
        super().__init__()
        self.config = _MockConfig()
        self.config.num_hidden_layers = num_layers
        self.model = _MockInnerModel()
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

    def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False):
        b, s = input_ids.shape
        torch.manual_seed(0)
        hidden_states = tuple(
            torch.randn(b, s, self.hidden_dim) + 0.1 * l
            for l in range(self.num_layers + 1)
        )
        logits = self.lm_head(hidden_states[-1])
        return _MockOutput(logits=logits, hidden_states=hidden_states)


class _MockTokenizer:
    bos_token_id = 1
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = [5 + (ord(c[0]) % 20) for c in text.split()] or [5]
        return ([self.bos_token_id] + ids) if add_special_tokens else ids


def test_intermediate_layer_index_mapping():
    assert get_intermediate_layer_indices(24) == [6, 12, 16, 20]
    assert get_intermediate_layer_indices(16) == [4, 8, 11, 13]
    assert get_intermediate_layer_indices(8) == [2, 4, 5, 7]


def test_resolve_model_components_and_single_extraction():
    model = _MockCausalLM(num_layers=8, hidden_dim=16, vocab_size=32)
    tok = _MockTokenizer()

    norm, lm_head, n_layers, final_normed = resolve_model_components(model)
    assert norm is model.model.norm
    assert lm_head is model.lm_head
    assert n_layers == 8
    assert final_normed is True

    layers = get_intermediate_layer_indices(n_layers)
    scalars, pooled = extract_single_intermediate_features(
        model=model,
        tokenizer=tok,
        prompt="Question: Capital of France?",
        response="Paris is the capital.",
        layer_indices=layers,
        probe_layers=[4, 6],
        device="cpu",
    )

    expected_names = get_intermediate_scalar_feature_names(layers)
    assert set(scalars.keys()) == set(expected_names)
    for k, v in scalars.items():
        assert isinstance(v, float)
        assert np.isfinite(v), f"Non-finite scalar {k}: {v}"
        if "js_div" in k or "kl_final" in k or "entropy" in k or "hidden_norm" in k:
            assert v >= 0.0

    assert "resp_mean_l4" in pooled and pooled["resp_mean_l4"].shape == (16,)
    assert "resp_last_l6" in pooled and pooled["resp_last_l6"].shape == (16,)
    assert "prompt_last_l4" in pooled and pooled["prompt_last_l4"].shape == (16,)


def test_logit_lens_identical_to_final_has_zero_divergence():
    torch.manual_seed(42)
    logits = torch.randn(4, 10)
    log_p = torch.log_softmax(logits, dim=-1)
    p = torch.softmax(logits, dim=-1)
    targets = [1, 2, 3, 4]
    step = torch.arange(4)
    ll = compute_logit_lens_metrics(
        layer_logits=logits,
        final_probs=p,
        final_log_probs=log_p,
        final_target_log_probs=log_p[step, targets],
        final_target_probs=p[step, targets],
        target_token_ids=targets,
        layer_idx=12,
    )
    assert abs(ll["l12_kl_final_to_layer"]) < 1e-5
    assert abs(ll["l12_js_div_to_final"]) < 1e-5
    assert abs(ll["l12_log_prob_gain"]) < 1e-5
    assert abs(ll["l12_prob_gain"]) < 1e-5


def test_geometry_metrics_bounds():
    h_p = torch.randn(5, 16)
    h_r = torch.randn(4, 16)
    h_f = h_r.mean(dim=0)
    g = compute_geometry_metrics(h_p, h_r, h_f, layer_idx=6)
    assert g["l6_hidden_norm_mean"] > 0.0
    assert -1.0001 <= g["l6_prompt_resp_cos"] <= 1.0001
    assert -1.0001 <= g["l6_tok_cos_smoothness"] <= 1.0001
    assert abs(g["l6_cos_to_final"] - 1.0) < 1e-5


def test_leak_free_layer_sweep_and_probe_bundle():
    rng = np.random.default_rng(42)
    n_total, n_layers, hidden_dim = 120, 8, 16
    y = np.array([0, 1] * (n_total // 2), dtype=np.int64)
    sources = np.array(["halueval", "truthfulqa", "fever"] * (n_total // 3))

    # Inject a truthful signal specifically in layer 5 of resp_mean
    resp_mean = rng.normal(0, 1, size=(n_total, n_layers, hidden_dim)).astype(np.float16)
    resp_mean[:, 4, 0] += (y * 2.5 - 1.25).astype(np.float16)
    resp_last = rng.normal(0, 1, size=(n_total, n_layers, hidden_dim)).astype(np.float16)
    prompt_last = rng.normal(0, 1, size=(n_total, n_layers, hidden_dim)).astype(np.float16)

    pools = {
        "resp_mean": resp_mean,
        "resp_last": resp_last,
        "prompt_last": prompt_last,
    }
    train_idx = np.arange(0, 90)
    test_idx = np.arange(90, 120)

    sweep = sweep_intermediate_layers(
        pools=pools,
        train_indices=train_idx,
        y_all=y,
        sources_all=sources,
        c_grid=(0.05, 0.2),
        pool_modes=("resp_mean", "resp_last"),
        n_splits=3,
        random_state=42,
    )
    assert sweep["best_by_mode"]["resp_mean"]["layer"] == 5
    assert sweep["best_by_mode"]["resp_mean"]["cv_roc_auc"] > 0.80

    selected = select_diverse_intermediate_layers(sweep, pool_mode="resp_mean", top_k=2, min_spacing=2)
    assert len(selected) == 2
    assert any(l == 5 for l, _ in selected)

    specs = [(l, "resp_mean", c) for l, c in selected]
    df_tr, df_te, bundle = fit_and_extract_probe_features(
        pools=pools,
        train_indices=train_idx,
        test_indices=test_idx,
        y_all=y,
        sources_all=sources,
        layer_c_specs=specs,
        n_splits=3,
        random_state=42,
    )
    assert len(df_tr) == 90
    assert len(df_te) == 30
    assert list(df_tr.columns) == list(df_te.columns)

    # Verify live scoring matches test row 0 exactly
    live_vecs = {
        f"resp_mean_l{l}": resp_mean[test_idx[0], l - 1, :].astype(np.float32)
        for l, _ in selected
    }
    scored = score_with_probe_bundle(live_vecs, bundle)
    for col in df_te.columns:
        assert abs(scored[col] - float(df_te.iloc[0][col])) < 1e-4


def test_inlp_debiased_probes_and_relative_logit_lens():
    from src.training.intermediate_models import (
        build_prompt_group_keys,
        get_relative_logit_lens_columns,
    )

    rng = np.random.default_rng(7)
    n_total, n_layers, hidden_dim = 120, 6, 16
    y = np.array([0, 1] * (n_total // 2), dtype=np.int64)
    sources = np.array(["halueval", "truthfulqa", "fever"] * (n_total // 3))
    prompts = np.array([f"q_{i // 3}" for i in range(n_total)])
    ids = np.array([f"id_{i}" for i in range(n_total)])

    group_keys = build_prompt_group_keys(sources, prompts, ids)
    assert group_keys[1] == "q_0" and group_keys[0] == "id_0" and group_keys[2] == "id_2"

    # Inject true signal in dim 0 and a strong nuisance bias in dim 1 correlated with ends_dot
    ends_dot = np.where(sources == "halueval", y, rng.integers(0, 2, size=n_total))
    resp_mean = rng.normal(0, 0.5, size=(n_total, n_layers, hidden_dim)).astype(np.float16)
    resp_mean[:, 3, 0] += (y * 2.0 - 1.0).astype(np.float16)
    resp_mean[:, 3, 1] += (ends_dot * 4.0 - 2.0).astype(np.float16)
    pools = {"resp_mean": resp_mean}

    train_idx = np.arange(0, 90)
    test_idx = np.arange(90, 120)
    df_tr, df_te, bundle = fit_and_extract_probe_features(
        pools=pools,
        train_indices=train_idx,
        test_indices=test_idx,
        y_all=y,
        sources_all=sources,
        layer_c_specs=[(4, "resp_mean", 0.05)],
        n_splits=3,
        random_state=42,
        groups_all=group_keys,
        nuisance_all=[ends_dot],
        probe_fit_mask_all=(sources != "halueval"),
        inlp_iters=5,
        include_prob_features=False,
        include_max_logit=False,
    )
    assert list(df_tr.columns) == ["probe_resp_mean_l4_logit", "probe_mean_logit", "probe_std_logit"]
    assert bundle["debiased_inlp"] is True

    live_vecs = {"resp_mean_l4": resp_mean[test_idx[0], 3, :].astype(np.float32)}
    scored = score_with_probe_bundle(live_vecs, bundle)
    for col in df_te.columns:
        assert abs(scored[col] - float(df_te.iloc[0][col])) < 1e-4

    rel = get_relative_logit_lens_columns([
        "l6_mean_log_prob", "l6_kl_final_to_layer", "l6_js_div_to_final",
        "l6_log_prob_gain", "l6_prob_gain", "l6_hidden_norm_std",
    ])
    assert rel == ["l6_kl_final_to_layer", "l6_js_div_to_final", "l6_log_prob_gain", "l6_prob_gain"]


def test_intermediate_model_dir_isolated_from_legacy():
    legacy_dir = get_saved_model_dir("Qwen/Qwen3.5-0.8B")
    inter_dir = get_intermediate_saved_model_dir("Qwen/Qwen3.5-0.8B")
    assert legacy_dir != inter_dir
    assert legacy_dir.name == "qwen3_5_0_8b"
    assert inter_dir.name == "qwen3_5_0_8b_intermediate"


def test_run_live_inference_with_intermediate_probing_mocked():
    from unittest.mock import MagicMock, patch
    from app.inference import run_live_inference
    from src.features.build_universal_features import UNIVERSAL_CORE_FEATURES
    from src.signals.token_signals import SequenceSignals

    internal = {
        "min_log_prob": -2.5, "mean_log_prob": -0.8, "mean_token_prob": 0.65,
        "token_prob_std": 0.22, "mean_entropy": 1.15, "max_entropy": 2.85,
        "entropy_std": 0.45, "log_perplexity": 0.8, "log_mean_token_rank": 0.55,
        "log_max_token_rank": 1.25, "log_rank_std": 0.40,
    }
    sc = {
        "exact_match_agreement": 0.6, "mean_pairwise_similarity": 0.88,
        "min_pairwise_similarity": 0.72, "max_pairwise_similarity": 0.96,
        "pairwise_similarity_std": 0.08,
    }
    nli = {
        "mean_pairwise_entailment": 0.75, "mean_pairwise_contradiction": 0.05,
        "nli_disagreement": 0.175,
    }
    inter_live = {"l12_mean_log_prob": -0.9, "probe_resp_mean_l12_logit": 0.42}
    probe_bundle = {
        "logit_lens_layers": [12],
        "probe_layers": [12],
        "feature_columns": list(UNIVERSAL_CORE_FEATURES) + ["l12_mean_log_prob", "probe_resp_mean_l12_logit"],
    }

    mock_lr = MagicMock()
    mock_lr.predict_proba.return_value = np.array([[0.3, 0.7]])
    mock_xgb = MagicMock()
    mock_xgb.predict_proba.return_value = np.array([[0.2, 0.8]])

    mock_signals = SequenceSignals(
        num_tokens=4, mean_token_prob=0.8, min_token_prob=0.6,
        mean_log_prob=-0.3, min_log_prob=-0.5, mean_entropy=0.4,
        max_entropy=0.8, entropy_std=0.1, token_prob_std=0.05,
        perplexity=1.35, tokens=[],
    )

    with patch("app.inference.generate_primary_response", return_value=("Paris.", "Prompt: France?")), \
         patch("app.inference.extract_internal_signals", return_value=(internal, mock_signals)), \
         patch("app.inference.run_self_consistency_probe", return_value=(["Paris."] * 5, sc)), \
         patch("app.inference.run_nli_probe", return_value=nli), \
         patch("app.inference.extract_intermediate_live_features", return_value=inter_live):
        res = run_live_inference(
            prompt="What is the capital of France?",
            causal_model=MagicMock(),
            tokenizer=MagicMock(),
            embedding_model=MagicMock(),
            nli_model=MagicMock(),
            nli_label_indices={"contradiction": 0, "entailment": 1, "neutral": 2},
            lr_pipeline=mock_lr,
            xgb_model=mock_xgb,
            use_intermediate_probing=True,
            probe_bundle=probe_bundle,
        )

    assert res["probing_mode"] == "intermediate"
    assert res["intermediate_features"] == inter_live
    assert pytest.approx(res["predicted_risk_xgb"], 1e-4) == 0.8
    assert pytest.approx(res["predicted_risk_lr"], 1e-4) == 0.7


def test_run_live_inference_both_detectors_shared_pass():
    from unittest.mock import MagicMock, patch
    from app.inference import run_live_inference
    from src.features.build_universal_features import UNIVERSAL_CORE_FEATURES
    from src.signals.token_signals import SequenceSignals

    internal = {f: 0.1 for f in UNIVERSAL_CORE_FEATURES[:11]}
    sc = {f: 0.5 for f in UNIVERSAL_CORE_FEATURES[11:16]}
    nli = {f: 0.2 for f in UNIVERSAL_CORE_FEATURES[16:19]}
    inter_live = {f"inter_{i}": float(i) * 0.1 for i in range(21)}
    probe_bundle = {"feature_columns": list(UNIVERSAL_CORE_FEATURES) + list(inter_live.keys())}

    std_lr = MagicMock()
    std_lr.predict_proba.return_value = np.array([[0.6, 0.4]])
    std_xgb = MagicMock()
    std_xgb.predict_proba.return_value = np.array([[0.5, 0.5]])

    int_lr = MagicMock()
    int_lr.predict_proba.return_value = np.array([[0.2, 0.8]])
    int_xgb = MagicMock()
    int_xgb.predict_proba.return_value = np.array([[0.1, 0.9]])

    mock_signals = SequenceSignals(
        num_tokens=4, mean_token_prob=0.8, min_token_prob=0.6,
        mean_log_prob=-0.3, min_log_prob=-0.5, mean_entropy=0.4,
        max_entropy=0.8, entropy_std=0.1, token_prob_std=0.05,
        perplexity=1.35, tokens=[],
    )

    with patch("app.inference.generate_primary_response", return_value=("Paris.", "Prompt: France?")) as mock_gen, \
         patch("app.inference.extract_internal_signals", return_value=(internal, mock_signals)), \
         patch("app.inference.run_self_consistency_probe", return_value=(["Paris."] * 5, sc)) as mock_sc, \
         patch("app.inference.run_nli_probe", return_value=nli) as mock_nli, \
         patch("app.inference.extract_intermediate_live_features", return_value=inter_live) as mock_inter:
        res = run_live_inference(
            prompt="What is the capital of France?",
            causal_model=MagicMock(),
            tokenizer=MagicMock(),
            embedding_model=MagicMock(),
            nli_model=MagicMock(),
            nli_label_indices={"contradiction": 0, "entailment": 1, "neutral": 2},
            detector_mode="both",
            standard_lr_pipeline=std_lr,
            standard_xgb_model=std_xgb,
            intermediate_lr_pipeline=int_lr,
            intermediate_xgb_model=int_xgb,
            probe_bundle=probe_bundle,
        )

    assert mock_gen.call_count == 1
    assert mock_sc.call_count == 1
    assert mock_nli.call_count == 1
    assert mock_inter.call_count == 1
    assert res["probing_mode"] == "both"
    dual = res["dual_detector_results"]
    assert dual is not None
    assert pytest.approx(dual["standard"]["xgb_probability"], 1e-4) == 0.5
    assert pytest.approx(dual["standard"]["lr_probability"], 1e-4) == 0.4
    assert pytest.approx(dual["standard"]["combined_probability"], 1e-4) == 0.45
    assert pytest.approx(dual["intermediate"]["xgb_probability"], 1e-4) == 0.9
    assert pytest.approx(dual["intermediate"]["lr_probability"], 1e-4) == 0.8
    assert pytest.approx(dual["intermediate"]["combined_probability"], 1e-4) == 0.85
    assert pytest.approx(res["predicted_risk_xgb"], 1e-4) == 0.7
    assert pytest.approx(res["predicted_risk_lr"], 1e-4) == 0.6
    assert pytest.approx(res["predicted_risk_combined"], 1e-4) == 0.65


def test_get_cached_models_switches_detector_mode():
    from unittest.mock import MagicMock, patch
    from app.config import (
        DEFAULT_DETECTOR_MODEL_TYPE,
        DETECTOR_MODEL_TYPES,
        get_cached_models,
        get_detector_mode_specs,
    )

    assert DEFAULT_DETECTOR_MODEL_TYPE == "standard"
    assert [m["slug"] for m in DETECTOR_MODEL_TYPES] == ["standard", "intermediate", "both"]
    assert get_detector_mode_specs("intermediate")["short_label"] == "40-FEATURE PROBING"
    assert get_detector_mode_specs("both")["short_label"] == "DUAL (19F + 40F)"

    std_lr, std_xgb = MagicMock(name="std_lr"), MagicMock(name="std_xgb")
    int_lr, int_xgb = MagicMock(name="int_lr"), MagicMock(name="int_xgb")
    bundle = {"feature_columns": ["f1", "f2"]}
    base_models = {
        "causal_model": None,
        "tokenizer": None,
        "embedding_model": None,
        "nli_model": None,
        "nli_label_indices": {},
        "lr_pipeline": std_lr,
        "xgb_model": std_xgb,
        "device": "cpu",
    }

    with patch("app.config._load_cached_models_resource", return_value=base_models), \
         patch("app.config.has_intermediate_models", return_value=True), \
         patch("app.config.get_intermediate_classifiers", return_value=(int_lr, int_xgb, bundle)):
        res_std = get_cached_models(model_id="Qwen/Qwen3.5-0.8B", target_device="cpu", use_intermediate_probing=False)
        res_int = get_cached_models(model_id="Qwen/Qwen3.5-0.8B", target_device="cpu", use_intermediate_probing=True)
        res_both = get_cached_models(model_id="Qwen/Qwen3.5-0.8B", target_device="cpu", detector_type="both")

    assert res_std["lr_pipeline"] is std_lr
    assert res_std["xgb_model"] is std_xgb
    assert res_std["probe_bundle"] is None
    assert res_std["probing_mode"] == "standard"

    assert res_int["lr_pipeline"] is int_lr
    assert res_int["xgb_model"] is int_xgb
    assert res_int["probe_bundle"] is bundle
    assert res_int["probing_mode"] == "intermediate"

    assert res_both["standard_lr_pipeline"] is std_lr
    assert res_both["standard_xgb_model"] is std_xgb
    assert res_both["intermediate_lr_pipeline"] is int_lr
    assert res_both["intermediate_xgb_model"] is int_xgb
    assert res_both["probe_bundle"] is bundle
    assert res_both["probing_mode"] == "both"


def test_sidebar_detector_model_toggle_in_app():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    sidebar_keys = [btn.key for btn in at.sidebar.button]
    assert "sidebar_nav_about" in sidebar_keys
    assert "sidebar_detector_standard" in sidebar_keys
    assert "sidebar_detector_intermediate" in sidebar_keys
    assert "sidebar_detector_both" in sidebar_keys
    assert "sidebar_nav_profile" in sidebar_keys

    # Verify ordering: below option menu (about) and above accounts option (profile)
    idx_about = sidebar_keys.index("sidebar_nav_about")
    idx_std = sidebar_keys.index("sidebar_detector_standard")
    idx_int = sidebar_keys.index("sidebar_detector_intermediate")
    idx_both = sidebar_keys.index("sidebar_detector_both")
    idx_profile = sidebar_keys.index("sidebar_nav_profile")
    assert idx_about < idx_std < idx_int < idx_both < idx_profile

    assert at.session_state["detector_model_type"] == "standard"

    # Switch to Intermediate Probing
    at.sidebar.button(key="sidebar_detector_intermediate").click().run()
    assert not at.exception
    assert at.session_state["detector_model_type"] == "intermediate"

    # Switch to Dual (Both 19F + 40F)
    at.sidebar.button(key="sidebar_detector_both").click().run()
    assert not at.exception
    assert at.session_state["detector_model_type"] == "both"

    # Switch back to Universal Core (19)
    at.sidebar.button(key="sidebar_detector_standard").click().run()
    assert not at.exception
    assert at.session_state["detector_model_type"] == "standard"


def test_dual_detector_mode_session_history_and_specs(monkeypatch):
    import csv
    import io
    from streamlit.testing.v1 import AppTest
    import app.session as session_mod
    from app.config import format_detector_mode_label, get_model_specs
    from app.session import (
        init_session,
        record_detector_activity,
        record_benchmark_activity,
        get_session_history,
        get_session_analytics,
        export_history_to_csv,
    )

    monkeypatch.setattr(session_mod.st, "session_state", {})

    std_meta = format_detector_mode_label("standard")
    int_meta = format_detector_mode_label("intermediate")
    both_meta = format_detector_mode_label("both")
    assert std_meta["slug"] == "standard"
    assert std_meta["label"] == "Universal Core (19F)"
    assert std_meta["feature_count"] == 19
    assert int_meta["slug"] == "intermediate"
    assert int_meta["label"] == "Intermediate Probing (40F)"
    assert int_meta["feature_count"] == 40
    assert both_meta["slug"] == "both"
    assert both_meta["label"] == "Dual Detectors (19F + 40F)"
    assert both_meta["feature_count"] == 40

    for model_name in ["Qwen 3.5 (0.8B)", "Llama 3.2 (1B Instruct)", "Gemma 3 (1B IT)"]:
        s_spec = get_model_specs(model_name, detector_type="standard")
        i_spec = get_model_specs(model_name, detector_type="intermediate")
        b_spec = get_model_specs(model_name, detector_type="both")
        assert s_spec["roc_val"] != i_spec["roc_val"]
        assert s_spec["acc_val"] != i_spec["acc_val"]
        assert s_spec["p_count"] == i_spec["p_count"] == b_spec["p_count"]
        assert "40F:" in b_spec["roc_val"] and "19F:" in b_spec["roc_val"]

    init_session(force_new=True)
    rec_std = record_detector_activity(
        prompt="What is the capital of France?",
        result={
            "generated_response": "Paris.",
            "predicted_risk_xgb": 0.10,
            "predicted_risk_lr": 0.14,
            "predicted_risk_combined": 0.12,
            "probing_mode": "standard",
            "feature_vector": [0.1] * 19,
            "intermediate_features": {},
            "total_latency_ms": 500.0,
            "internal_signals": {"num_tokens": 2, "perplexity": 1.2, "mean_entropy": 0.2},
        },
        model_name="Qwen 3.5 (0.8B)",
    )
    assert rec_std["probing_mode"] == "standard"
    assert rec_std["detector_label"] == "Universal Core (19F)"
    assert rec_std["telemetry"]["feature_vector_len"] == 19

    rec_int = record_detector_activity(
        prompt="Who wrote The Odyssey?",
        result={
            "generated_response": "Homer.",
            "predicted_risk_xgb": 0.16,
            "predicted_risk_lr": 0.20,
            "predicted_risk_combined": 0.18,
            "probing_mode": "intermediate",
            "feature_vector": [0.1] * 19,
            "intermediate_features": {f"inter_{i}": 0.2 for i in range(21)},
            "total_latency_ms": 600.0,
            "internal_signals": {"num_tokens": 2, "perplexity": 1.3, "mean_entropy": 0.25},
        },
        model_name="Qwen 3.5 (0.8B)",
    )
    assert rec_int["probing_mode"] == "intermediate"
    assert rec_int["detector_label"] == "Intermediate Probing (40F)"
    assert rec_int["telemetry"]["feature_vector_len"] == 40

    rec_bm = record_benchmark_activity(
        prompt="Compare Paris and Rome",
        benchmark_results={
            "Qwen 3.5 (0.8B)": {
                "generated_response": "Paris and Rome.",
                "predicted_risk_xgb": 0.14,
                "predicted_risk_lr": 0.16,
                "predicted_risk_combined": 0.15,
                "probing_mode": "intermediate",
                "feature_vector": [0.1] * 19,
                "intermediate_features": {f"inter_{i}": 0.2 for i in range(21)},
                "total_latency_ms": 700.0,
                "internal_signals": {"num_tokens": 4, "perplexity": 1.4, "mean_entropy": 0.3},
            }
        },
        probing_mode="intermediate",
    )
    assert rec_bm["probing_mode"] == "intermediate"
    assert rec_bm["detector_label"] == "Intermediate Probing (40F)"
    assert rec_bm["model_summaries"][0]["probing_mode"] == "intermediate"

    rec_both = record_detector_activity(
        prompt="Who walked on Mars?",
        result={
            "generated_response": "No human has walked on Mars.",
            "predicted_risk_xgb": 0.25,
            "predicted_risk_lr": 0.25,
            "predicted_risk_combined": 0.25,
            "probing_mode": "both",
            "dual_detector_results": {
                "standard": {"xgb_probability": 0.30, "lr_probability": 0.30, "combined_probability": 0.30},
                "intermediate": {"xgb_probability": 0.20, "lr_probability": 0.20, "combined_probability": 0.20},
            },
            "feature_vector": [0.1] * 19,
            "intermediate_features": {f"inter_{i}": 0.2 for i in range(21)},
            "total_latency_ms": 650.0,
            "internal_signals": {"num_tokens": 5, "perplexity": 1.2, "mean_entropy": 0.2},
        },
        model_name="Qwen 3.5 (0.8B)",
    )
    assert rec_both["probing_mode"] == "both"
    assert rec_both["detector_label"] == "Dual Detectors (19F + 40F)"
    assert rec_both["telemetry"]["feature_vector_len"] == 40

    analytics = get_session_analytics()
    assert analytics["total_checks"] == 4
    assert analytics["standard_count"] == 1
    assert analytics["intermediate_count"] == 2
    assert analytics["both_count"] == 1

    csv_text = export_history_to_csv()
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert "Detector Mode" in rows[0]
    assert "19F Core Risk Pct" in rows[0]
    assert "40F Probing Risk Pct" in rows[0]
    mode_idx = rows[0].index("Detector Mode")
    exported_modes = [r[mode_idx] for r in rows[1:]]
    assert "Universal Core (19F)" in exported_modes
    assert "Intermediate Probing (40F)" in exported_modes
    assert "Dual Detectors (19F + 40F)" in exported_modes

    # Verify Streamlit views render cleanly in both detector modes (including populated History cards)
    from pathlib import Path

    history_snapshot = get_session_history()
    monkeypatch.undo()

    app_path = str(Path(__file__).resolve().parents[1] / "app" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    at.session_state["history"] = history_snapshot
    at.sidebar.button(key="sidebar_nav_history").click().run()
    assert not at.exception

    mode_filter = [sb for sb in at.selectbox if sb.key == "hist_detector_filter"]
    assert len(mode_filter) == 1
    mode_filter[0].set_value("Dual Detectors (19F + 40F)").run()
    assert not at.exception
    mode_filter[0].set_value("Intermediate Probing (40F)").run()
    assert not at.exception
    mode_filter[0].set_value("Universal Core (19F)").run()
    assert not at.exception
    mode_filter[0].set_value("All Detectors").run()
    assert not at.exception

    for slug in ["benchmark_mode", "system_health"]:
        at.sidebar.button(key=f"sidebar_nav_{slug}").click().run()
        assert not at.exception

    at.sidebar.button(key="sidebar_detector_intermediate").click().run()
    assert not at.exception
    assert at.session_state["detector_model_type"] == "intermediate"

    for slug in ["benchmark_mode", "history", "system_health", "detector"]:
        at.sidebar.button(key=f"sidebar_nav_{slug}").click().run()
        assert not at.exception

    at.sidebar.button(key="sidebar_detector_both").click().run()
    assert not at.exception
    assert at.session_state["detector_model_type"] == "both"

    for slug in ["benchmark_mode", "history", "system_health", "detector"]:
        at.sidebar.button(key=f"sidebar_nav_{slug}").click().run()
        assert not at.exception


def test_dual_detector_populated_dashboard_and_benchmark_render():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from src.features.build_universal_features import UNIVERSAL_CORE_FEATURES

    dual_result = {
        "prompt": "Who was the first person to walk on the Moon?",
        "context": None,
        "model_id": "Qwen/Qwen3.5-0.8B",
        "generated_response": "Neil Armstrong.",
        "internal_signals": {
            "min_log_prob": -0.5, "mean_log_prob": -0.2, "mean_token_prob": 0.85,
            "token_prob_std": 0.05, "mean_entropy": 0.3, "max_entropy": 0.6,
            "entropy_std": 0.1, "log_perplexity": 0.2, "log_mean_token_rank": 0.1,
            "log_max_token_rank": 0.2, "log_rank_std": 0.05,
            "num_tokens": 3, "perplexity": 1.22, "tokens": [],
        },
        "token_details": [],
        "feature_contributions": [
            {"feature": "mean_entropy", "display_name": "Mean Entropy", "value": 0.3, "contribution": -0.2, "direction": "decreases risk", "magnitude": 0.2, "base_value": 0.0}
        ],
        "shap_base_value": 0.0,
        "evidence_analysis": {"has_reference_context": False},
        "consistency_responses": ["Neil Armstrong."] * 5,
        "self_consistency_features": {
            "exact_match_agreement": 1.0, "mean_pairwise_similarity": 1.0,
            "min_pairwise_similarity": 1.0, "max_pairwise_similarity": 1.0,
            "pairwise_similarity_std": 0.0,
        },
        "nli_features": {"mean_pairwise_entailment": 0.9, "mean_pairwise_contradiction": 0.01, "nli_disagreement": 0.05},
        "nli_scores": {"mean_pairwise_entailment": 0.9, "mean_pairwise_contradiction": 0.01, "nli_disagreement": 0.05},
        "feature_vector": {f: 0.1 for f in UNIVERSAL_CORE_FEATURES},
        "probing_mode": "both",
        "intermediate_features": {f"inter_{i}": 0.2 for i in range(21)},
        "dual_detector_results": {
            "standard": {
                "slug": "standard", "label": "Universal Core (19F)", "feature_count": 19,
                "xgb_probability": 0.20, "lr_probability": 0.24, "combined_probability": 0.22,
                "risk_level": "Low Risk",
                "feature_contributions": [
                    {"feature": "mean_entropy", "display_name": "Mean Entropy", "value": 0.3, "contribution": -0.1, "direction": "decreases risk", "magnitude": 0.1, "base_value": 0.0}
                ],
                "shap_base_value": 0.0,
            },
            "intermediate": {
                "slug": "intermediate", "label": "Intermediate Probing (40F)", "feature_count": 40,
                "xgb_probability": 0.12, "lr_probability": 0.16, "combined_probability": 0.14,
                "risk_level": "Low Risk",
                "feature_contributions": [
                    {"feature": "inter_0", "display_name": "Inter 0", "value": 0.2, "contribution": -0.2, "direction": "decreases risk", "magnitude": 0.2, "base_value": 0.0}
                ],
                "shap_base_value": 0.0,
            },
        },
        "predicted_risk_xgb": 0.16,
        "predicted_risk_lr": 0.20,
        "predicted_risk_combined": 0.18,
        "xgb_hallucination_probability": 0.16,
        "lr_hallucination_probability": 0.20,
        "combined_hallucination_probability": 0.18,
        "risk_level": "Low Risk",
        "stage_latencies_ms": {"1. model loading": 5.0, "2. response generation": 100.0},
        "total_latency_ms": 105.0,
    }

    app_path = str(Path(__file__).resolve().parents[1] / "app" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    at.session_state["detector_model_type"] = "both"
    at.session_state["inference_result"] = dual_result
    at.session_state["bm_results"] = {"Qwen 3.5 (0.8B)": dual_result}
    at.session_state["bm_prompt_ran"] = dual_result["prompt"]
    at.run()
    assert not at.exception

    at.sidebar.button(key="sidebar_nav_benchmark_mode").click().run()
    assert not at.exception
