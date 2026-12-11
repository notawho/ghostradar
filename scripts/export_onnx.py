"""Export FlowMatchingDiT checkpoint to a self-contained FP16-weighted ONNX model (<50 MB)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from ghostradar.config import GLOBAL_DIM, NUM_AGENTS, PRED_DIM, T_HIST, T_PRED
from ghostradar.models.flow_dit import HIST_INPUT_DIM, FlowMatchingDiT, count_parameters

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CKPT = _REPO_ROOT / "demo_assets" / "flow_dit_dust2.pt"
_FALLBACK_CKPT = _REPO_ROOT / "checkpoints" / "flow_dit_dust2.pt"
_DEFAULT_ONNX = _REPO_ROOT / "demo_assets" / "flow_dit_dust2.onnx"


class _FlowDiTONNXWrapper(nn.Module):
    """ONNX-exportable wrapper accepting explicit float32/int64 tensors."""

    def __init__(self, model: FlowMatchingDiT) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        y_tau: torch.Tensor,
        tau: torch.Tensor,
        hist: torch.Tensor,
        obs_mask: torch.Tensor,
        cond: torch.Tensor,
        observer_side: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(
            y_tau=y_tau,
            tau=tau,
            hist=hist,
            obs_mask=obs_mask > 0.5,
            cond=cond,
            observer_side=observer_side,
        )


def _compress_large_initializers_to_fp16(model_proto: onnx.ModelProto, min_numel: int = 1024) -> int:
    """Convert large >=2D FP32 weight initializers to FP16 with inline Cast(to=FLOAT) nodes."""
    graph = model_proto.graph
    target_inits: dict[str, onnx.TensorProto] = {}
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT and len(init.dims) >= 2:
            numel = 1
            for d in init.dims:
                numel *= int(d)
            if numel >= min_numel:
                target_inits[init.name] = init

    if not target_inits:
        return 0

    converted = 0
    cast_nodes: list[onnx.NodeProto] = []
    used_names: set[str] = {n.name for n in graph.node if n.name}

    for name, init in target_inits.items():
        arr_f32 = numpy_helper.to_array(init)
        arr_f16 = arr_f32.astype(np.float16)
        fp16_name = f"{name}_fp16"
        fp16_tensor = numpy_helper.from_array(arr_f16, name=fp16_name)

        # Replace initializer in-place
        for idx, existing in enumerate(graph.initializer):
            if existing.name == name:
                graph.initializer[idx].CopyFrom(fp16_tensor)
                break

        cast_name = f"Cast_{name}_to_fp32"
        while cast_name in used_names:
            cast_name += "_c"
        used_names.add(cast_name)

        cast_node = helper.make_node(
            "Cast",
            inputs=[fp16_name],
            outputs=[name],
            name=cast_name,
            to=TensorProto.FLOAT,
        )
        cast_nodes.append(cast_node)
        converted += 1

    # Prepend Cast nodes so all downstream consumers see FP32 tensors
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(existing_nodes)
    return converted


def export_to_onnx(ckpt_path: Path, out_path: Path) -> None:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt.get("model_config") or {}
    model = FlowMatchingDiT(**model_cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    num_params = count_parameters(model)

    wrapper = _FlowDiTONNXWrapper(model).eval()

    rng = np.random.default_rng(42)
    dummy_k = 4
    y_tau = torch.from_numpy(rng.standard_normal((dummy_k, T_PRED, NUM_AGENTS, PRED_DIM), dtype=np.float32))
    tau = torch.tensor([0.35], dtype=torch.float32)
    hist = torch.from_numpy(rng.standard_normal((1, T_HIST, NUM_AGENTS, HIST_INPUT_DIM), dtype=np.float32))
    obs_mask = torch.ones((1, T_HIST, NUM_AGENTS), dtype=torch.float32)
    cond = torch.from_numpy(rng.standard_normal((1, T_HIST, GLOBAL_DIM), dtype=np.float32))
    observer_side = torch.tensor([0], dtype=torch.int64)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_onnx_path = out_path.with_suffix(".raw.onnx")

    torch.onnx.export(
        wrapper,
        (y_tau, tau, hist, obs_mask, cond, observer_side),
        str(raw_onnx_path),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        dynamo=False,
        input_names=["y_tau", "tau", "hist", "obs_mask", "cond", "observer_side"],
        output_names=["v_pred"],
        dynamic_axes={
            "y_tau": {0: "num_samples"},
            "v_pred": {0: "num_samples"},
        },
    )

    model_proto = onnx.load(str(raw_onnx_path), load_external_data=True)
    converted = _compress_large_initializers_to_fp16(model_proto, min_numel=1024)

    # Set model_parameters metadata
    existing_meta = {p.key: p for p in model_proto.metadata_props}
    if "model_parameters" in existing_meta:
        existing_meta["model_parameters"].value = str(num_params)
    else:
        prop = model_proto.metadata_props.add()
        prop.key = "model_parameters"
        prop.value = str(num_params)

    onnx.save_model(model_proto, str(out_path), save_as_external_data=False)
    if raw_onnx_path.exists():
        raw_onnx_path.unlink()
    raw_data_path = Path(f"{raw_onnx_path}.data")
    if raw_data_path.exists():
        raw_data_path.unlink()

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported ONNX model: {out_path} ({size_mb:.2f} MB), compressed {converted} FP16 weights")
    if size_mb >= 50.0:
        raise RuntimeError(f"ONNX file size {size_mb:.2f} MB exceeds 50 MB limit")

    # Verify numerical parity against PyTorch FP32 for K=1 and K=4
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    for k_test in (1, 4):
        yt = torch.from_numpy(
            rng.standard_normal((k_test, T_PRED, NUM_AGENTS, PRED_DIM), dtype=np.float32)
        )
        with torch.no_grad():
            pt_out = wrapper(yt, tau, hist, obs_mask, cond, observer_side).numpy()

        ort_out = sess.run(
            ["v_pred"],
            {
                "y_tau": yt.numpy(),
                "tau": tau.numpy(),
                "hist": hist.numpy(),
                "obs_mask": obs_mask.numpy(),
                "cond": cond.numpy(),
                "observer_side": observer_side.numpy(),
            },
        )[0]

        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
        print(f"Parity check K={k_test}: max_abs_diff={max_diff:.6f}, mean_abs_diff={mean_diff:.6f}")
        if not np.isfinite(max_diff) or max_diff > 1e-2:
            raise RuntimeError(f"ONNX parity check failed for K={k_test}: max_abs_diff={max_diff}")


if __name__ == "__main__":
    ckpt = _DEFAULT_CKPT if _DEFAULT_CKPT.is_file() else _FALLBACK_CKPT
    export_to_onnx(ckpt, _DEFAULT_ONNX)
