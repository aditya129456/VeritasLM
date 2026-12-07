"""
Infrastructure, Model Specifications, and Hardware Detection Configuration.
"""

import os
import platform
import sys
import torch
import streamlit as st

from app.inference import load_inference_models, get_intermediate_classifiers
from src.utils.model_registry import has_intermediate_models


MODEL_OPTIONS = {
    "Qwen 3.5 (0.8B)": "Qwen/Qwen3.5-0.8B",
    "Llama 3.2 (1B Instruct)": "meta-llama/Llama-3.2-1B-Instruct",
    "Gemma 3 (1B IT)": "google/gemma-3-1b-it",
}

DETECTOR_MODEL_TYPES = [
    {
        "slug": "standard",
        "label": "Universal Core (19)",
        "short_label": "19-FEATURE CORE",
        "icon": ":material/analytics:",
        "meta": "19 features · Logits + SC + NLI",
        "help": "Standard Universal Core detector using 19 output-level signals, self-consistency, and NLI agreement.",
    },
    {
        "slug": "intermediate",
        "label": "Intermediate Probing",
        "short_label": "40-FEATURE PROBING",
        "icon": ":material/neurology:",
        "meta": "40 features · Debiased Probes + Logit-Lens",
        "help": "Intermediate-layer probing detector fusing the 19 Universal Core signals with 21 surface-debiased hidden-state probe and relative logit-lens features.",
    },
]

DEFAULT_DETECTOR_MODEL_TYPE = "standard"


def get_detector_mode_specs(detector_type: str) -> dict:
    """Return display metadata for the active detector model type ('standard' or 'intermediate')."""
    for item in DETECTOR_MODEL_TYPES:
        if item["slug"] == detector_type:
            return item
    return DETECTOR_MODEL_TYPES[0]


def format_detector_mode_label(probing_mode: str = "standard") -> dict:
    """Return canonical badge & display labels for a record's probing_mode ('standard' or 'intermediate')."""
    mode = "intermediate" if str(probing_mode).lower() == "intermediate" else "standard"
    if mode == "intermediate":
        return {
            "slug": "intermediate",
            "label": "Intermediate Probing (40F)",
            "short_tag": "40F PROBING",
            "badge_class": "live-badge-cyan",
            "feature_count": 40,
        }
    return {
        "slug": "standard",
        "label": "Universal Core (19F)",
        "short_tag": "19F CORE",
        "badge_class": "live-badge-zinc",
        "feature_count": 19,
    }


def get_model_specs(model_name: str, detector_type: str = "standard"):
    """
    Retrieve architecture and empirical holdout benchmark metrics for a model
    and detector type ('standard' or 'intermediate').
    """
    is_inter = (str(detector_type).lower() == "intermediate")
    if "Llama" in model_name:
        metrics = (
            {
                "roc_val": "0.8891 (XGB) / 0.8269 (LR)",
                "pr_val": "0.8754 (XGB) / 0.8035 (LR)",
                "acc_val": "81.25% (XGB)",
                "ece_val": "0.0476",
            }
            if is_inter
            else {
                "roc_val": "0.7450 (XGB) / 0.6929 (LR)",
                "pr_val": "0.7492 (XGB) / 0.6681 (LR)",
                "acc_val": "66.88% (XGB)",
                "ece_val": "0.0392",
            }
        )
        return {
            "p_count": "1.23 B",
            **metrics,
            "arch": "LlamaForCausalLM (32 Layers, GQA)",
            "ctx_len": "128k Tokens (RoPE)",
        }
    elif "Gemma" in model_name:
        metrics = (
            {
                "roc_val": "0.8930 (XGB) / 0.8397 (LR)",
                "pr_val": "0.8806 (XGB) / 0.8227 (LR)",
                "acc_val": "79.38% (XGB)",
                "ece_val": "0.0417",
            }
            if is_inter
            else {
                "roc_val": "0.7913 (XGB) / 0.7092 (LR)",
                "pr_val": "0.7914 (XGB) / 0.7054 (LR)",
                "acc_val": "71.50% (XGB)",
                "ece_val": "0.0410",
            }
        )
        return {
            "p_count": "1.00 B",
            **metrics,
            "arch": "Gemma3ForCausalLM (GeGLU, RMSNorm)",
            "ctx_len": "32k Tokens",
        }
    else:
        metrics = (
            {
                "roc_val": "0.9131 (XGB) / 0.8456 (LR)",
                "pr_val": "0.9101 (XGB) / 0.8371 (LR)",
                "acc_val": "81.75% (XGB)",
                "ece_val": "0.0554",
            }
            if is_inter
            else {
                "roc_val": "0.7688 (XGB) / 0.7079 (LR)",
                "pr_val": "0.7795 (XGB) / 0.7124 (LR)",
                "acc_val": "67.88% (XGB)",
                "ece_val": "0.0341",
            }
        )
        return {
            "p_count": "0.80 B",
            **metrics,
            "arch": "Qwen3_5ForConditionalGeneration (24 Layers, SwiGLU)",
            "ctx_len": "32k Tokens",
        }


@st.cache_resource
def get_hardware_info():
    """
    Dynamically detect host CPU and GPU hardware without hardcoded strings.
    """
    cpu_name = None
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    if not cpu_name:
        cpu_name = platform.processor() or platform.machine() or "Host Processor"

    cpu_cores = os.cpu_count() or 1
    cpu_display = f"{cpu_name} ({cpu_cores} vCPUs)"

    cuda_available = torch.cuda.is_available()
    gpu_name = None
    gpu_display = None
    gpu_count = 0
    if cuda_available:
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0) if gpu_count > 0 else "CUDA Device"
        try:
            total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            gpu_display = f"{gpu_name} ({total_mem_gb:.1f} GB)"
        except Exception:
            gpu_display = gpu_name

    return {
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_display": gpu_display,
        "gpu_count": gpu_count,
        "cpu_name": cpu_name,
        "cpu_display": cpu_display,
    }


@st.cache_resource(show_spinner="Initializing neural pipelines and cached weights...")
def _load_cached_models_resource(model_id: str = "Qwen/Qwen3.5-0.8B", target_device: str = "cuda:0"):
    effective_device = target_device if (torch.cuda.is_available() and "cuda" in target_device) else "cpu"
    return load_inference_models(
        device=effective_device,
        model_id=model_id,
    )


def get_cached_models(
    model_id: str = "Qwen/Qwen3.5-0.8B",
    target_device: str = "cuda:0",
    use_intermediate_probing: bool = False,
):
    """
    Load and persist models in Streamlit's resource cache across sessions and reruns.
    Ensures device placement matches target_device even if cached object was relocated.
    Supports Qwen3.5-0.8B, Llama 3.2 1B Instruct, and Gemma 3 1B IT in both
    Standard (Universal Core) and Intermediate-Layer Probing modes.
    """
    effective_device = target_device if (torch.cuda.is_available() and "cuda" in target_device) else "cpu"
    models = _load_cached_models_resource(model_id=model_id, target_device=effective_device)
    causal_model = models.get("causal_model")
    if causal_model is not None and hasattr(causal_model, "parameters"):
        try:
            curr_dev = str(next(causal_model.parameters()).device)
            if ("cuda" in effective_device and "cuda" not in curr_dev) or ("cpu" in effective_device and "cuda" in curr_dev):
                causal_model.to(effective_device)
                models["device"] = effective_device
        except Exception:
            pass
    emb_model = models.get("embedding_model")
    if emb_model is not None and hasattr(emb_model, "to"):
        try:
            emb_dev = str(getattr(emb_model, "device", ""))
            if ("cuda" in effective_device and "cuda" not in emb_dev) or ("cpu" in effective_device and "cuda" in emb_dev):
                emb_model.to(effective_device)
        except Exception:
            pass

    nli_model = models.get("nli_model")
    if nli_model is not None:
        try:
            target_obj = getattr(nli_model, "model", nli_model)
            if hasattr(target_obj, "to"):
                curr_nli_dev = str(getattr(target_obj, "device", ""))
                if ("cuda" in effective_device and "cuda" not in curr_nli_dev) or ("cpu" in effective_device and "cuda" in curr_nli_dev):
                    target_obj.to(effective_device)
        except Exception:
            pass

    resolved = dict(models)
    if use_intermediate_probing:
        if not has_intermediate_models(model_id):
            raise FileNotFoundError(
                f"Intermediate-layer probing artifacts not found for '{model_id}'."
            )
        inter_lr, inter_xgb, inter_bundle = get_intermediate_classifiers(model_id=model_id)
        resolved["lr_pipeline"] = inter_lr
        resolved["xgb_model"] = inter_xgb
        resolved["probe_bundle"] = inter_bundle
        resolved["probing_mode"] = "intermediate"
    else:
        resolved["probe_bundle"] = None
        resolved["probing_mode"] = "standard"

    return resolved
