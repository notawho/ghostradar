"""Flow Matching DiT, LSTM baseline, and ODE sampler modules."""

from __future__ import annotations

from typing import Any

from ghostradar.models.onnx_sampler import sample_trajectories_onnx

__all__ = [
    "EncodedContext",
    "FlowMatchingDiT",
    "MultiAgentLSTMBaseline",
    "apply_counterfactual_overrides",
    "bilinear_sample_2d",
    "build_wall_penalty_field",
    "compute_flow_matching_loss",
    "compute_lstm_loss",
    "count_parameters",
    "inject_counterfactual_smokes",
    "sample_trajectories",
    "sample_trajectories_onnx",
]

_TORCH_EXPORTS: dict[str, tuple[str, str]] = {
    "EncodedContext": ("ghostradar.models.flow_dit", "EncodedContext"),
    "FlowMatchingDiT": ("ghostradar.models.flow_dit", "FlowMatchingDiT"),
    "bilinear_sample_2d": ("ghostradar.models.flow_dit", "bilinear_sample_2d"),
    "build_wall_penalty_field": ("ghostradar.models.flow_dit", "build_wall_penalty_field"),
    "compute_flow_matching_loss": ("ghostradar.models.flow_dit", "compute_flow_matching_loss"),
    "count_parameters": ("ghostradar.models.flow_dit", "count_parameters"),
    "MultiAgentLSTMBaseline": ("ghostradar.models.lstm_baseline", "MultiAgentLSTMBaseline"),
    "compute_lstm_loss": ("ghostradar.models.lstm_baseline", "compute_lstm_loss"),
    "apply_counterfactual_overrides": (
        "ghostradar.models.sampler",
        "apply_counterfactual_overrides",
    ),
    "inject_counterfactual_smokes": (
        "ghostradar.models.sampler",
        "inject_counterfactual_smokes",
    ),
    "sample_trajectories": ("ghostradar.models.sampler", "sample_trajectories"),
}


def __getattr__(name: str) -> Any:
    if name in _TORCH_EXPORTS:
        mod_path, attr_name = _TORCH_EXPORTS[name]
        mod = __import__(mod_path, fromlist=[attr_name])
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
