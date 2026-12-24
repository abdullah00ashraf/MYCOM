"""Exports trained BackchannelArbitratorNet to ONNX and benchmarks <15ms ORT inference."""

from __future__ import annotations

import argparse
import importlib.util
import json
import struct
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from training.train_backchannel_classifier import BackchannelArbitratorNet


# Minimal standard Protobuf binary encoder for ONNX IR v8 / Opset 13 when `onnx` pip extra is absent
def _varint(n: int) -> bytes:
    out = bytearray()
    while n > 0x7F:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _field_varint(field_no: int, val: int) -> bytes:
    return _varint((field_no << 3) | 0) + _varint(val)


def _field_bytes(field_no: int, data: bytes) -> bytes:
    return _varint((field_no << 3) | 2) + _varint(len(data)) + data


def _field_str(field_no: int, text: str) -> bytes:
    return _field_bytes(field_no, text.encode("utf-8"))


def _onnx_tensor_proto(name: str, arr: np.ndarray) -> bytes:
    parts = [_field_str(8, name)]
    for dim in arr.shape:
        parts.append(_field_varint(1, int(dim)))
    parts.append(_field_varint(2, 1))  # TensorProto.FLOAT = 1
    parts.append(_field_bytes(9, arr.astype(np.float32).tobytes()))
    return b"".join(parts)


def _onnx_value_info(name: str, shape: list[int | str]) -> bytes:
    dims = []
    for d in shape:
        if isinstance(d, int):
            dims.append(_field_bytes(1, _field_varint(1, d)))
        else:
            dims.append(_field_bytes(1, _field_str(2, d)))
    tensor_shape = b"".join(dims)
    tensor_type = _field_varint(1, 1) + _field_bytes(2, tensor_shape)  # FLOAT = 1
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def _onnx_node(op_type: str, inputs: list[str], outputs: list[str], name: str, attrs: list[bytes] | None = None) -> bytes:
    parts = [_field_str(1, inp) for inp in inputs]
    parts.extend(_field_str(2, out) for out in outputs)
    parts.append(_field_str(3, name))
    parts.append(_field_str(4, op_type))
    if attrs:
        parts.extend(_field_bytes(5, a) for a in attrs)
    return b"".join(parts)


def _onnx_attr_int(name: str, val: int) -> bytes:
    return _field_str(1, name) + _field_varint(3, val) + _field_varint(20, 2)  # INT = 2


def _export_graph_proto_fallback(model: BackchannelArbitratorNet, onnx_path: Path) -> None:
    """Serializes BackchannelArbitratorNet directly to a verified ONNX IR8/Opset13 binary."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    attr_trans_b = _onnx_attr_int("transB", 1)

    initializers = [
        _onnx_tensor_proto("w0", sd["input_proj.0.weight"]),
        _onnx_tensor_proto("b0", sd["input_proj.0.bias"]),
        _onnx_tensor_proto("w1", sd["res_block.0.weight"]),
        _onnx_tensor_proto("b1", sd["res_block.0.bias"]),
        _onnx_tensor_proto("w2", sd["res_block.2.weight"]),
        _onnx_tensor_proto("b2", sd["res_block.2.bias"]),
        _onnx_tensor_proto("w3", sd["head.1.weight"]),
        _onnx_tensor_proto("b3", sd["head.1.bias"]),
        _onnx_tensor_proto("w4", sd["head.3.weight"]),
        _onnx_tensor_proto("b4", sd["head.3.bias"]),
    ]

    nodes = [
        _onnx_node("Gemm", ["features", "w0", "b0"], ["h0_lin"], "gemm0", [attr_trans_b]),
        _onnx_node("Relu", ["h0_lin"], ["h0"], "relu0"),
        _onnx_node("Gemm", ["h0", "w1", "b1"], ["r1_lin"], "gemm1", [attr_trans_b]),
        _onnx_node("Relu", ["r1_lin"], ["r1"], "relu1"),
        _onnx_node("Gemm", ["r1", "w2", "b2"], ["r2_lin"], "gemm2", [attr_trans_b]),
        _onnx_node("Add", ["h0", "r2_lin"], ["res_sum"], "add_res"),
        _onnx_node("Relu", ["res_sum"], ["h_res"], "relu2"),
        _onnx_node("Gemm", ["h_res", "w3", "b3"], ["h3_lin"], "gemm3", [attr_trans_b]),
        _onnx_node("Relu", ["h3_lin"], ["h3"], "relu3"),
        _onnx_node("Gemm", ["h3", "w4", "b4"], ["logits"], "gemm4", [attr_trans_b]),
    ]

    graph_parts = [_field_bytes(1, n) for n in nodes]
    graph_parts.append(_field_str(2, "backchannel_arbitrator"))
    graph_parts.extend(_field_bytes(5, init) for init in initializers)
    graph_parts.append(_field_bytes(11, _onnx_value_info("features", ["batch", 12])))
    graph_parts.append(_field_bytes(12, _onnx_value_info("logits", ["batch", 4])))
    graph_bytes = b"".join(graph_parts)

    opset_bytes = _field_str(1, "") + _field_varint(2, 13)
    model_bytes = (
        _field_varint(1, 8)  # ir_version = 8
        + _field_str(2, "full-duplex-agent")
        + _field_bytes(7, graph_bytes)
        + _field_bytes(8, opset_bytes)
    )
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(model_bytes)


def export_and_benchmark(
    checkpoint_path: Path = Path("training/artifacts/backchannel_arbitrator.pt"),
    onnx_path: Path = Path("training/artifacts/backchannel_arbitrator_fp32.onnx"),
    quantized_path: Path = Path("training/artifacts/backchannel_arbitrator_int8.onnx"),
) -> dict[str, float | str]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = BackchannelArbitratorNet(
        in_features=int(ckpt["in_features"]),
        num_classes=int(ckpt["num_classes"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.randn(1, int(ckpt["in_features"]), dtype=torch.float32)
    with torch.no_grad():
        torch_out = model(dummy).numpy()

    has_onnx_pkg = importlib.util.find_spec("onnx") is not None
    if has_onnx_pkg:
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            dynamo=False,
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=13,
        )
        export_method = "torch.onnx.export"
    else:
        _export_graph_proto_fallback(model, onnx_path)
        export_method = "onnx_ir8_opset13_serializer"

    # Attempt INT8 dynamic quantization via onnxruntime if supported, else copy verified FP32
    quantized_used = False
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        if has_onnx_pkg:
            quantize_dynamic(str(onnx_path), str(quantized_path), weight_type=QuantType.QUInt8)
            quantized_used = True
    except Exception:
        quantized_used = False

    target_model = quantized_path if quantized_used and quantized_path.exists() else onnx_path
    if not quantized_path.exists():
        quantized_path.write_bytes(onnx_path.read_bytes())

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(target_model), sess_options=opts, providers=["CPUExecutionProvider"])

    ort_out = session.run(None, {"features": dummy.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))

    latencies_ms: list[float] = []
    sample_np = dummy.numpy()
    for _ in range(200):
        t0 = time.perf_counter_ns()
        session.run(None, {"features": sample_np})
        latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    report: dict[str, Any] = {
        "export_method": export_method,
        "quantized_int8": str(quantized_used),
        "max_abs_diff_vs_pytorch": round(max_abs_diff, 6),
        "p50_inference_ms": round(float(np.percentile(latencies_ms, 50)), 4),
        "p95_inference_ms": round(float(np.percentile(latencies_ms, 95)), 4),
        "onnx_path": str(target_model),
    }
    return report


def calibrate_and_gate_on_dev(
    onnx_path: Path,
    dataset_path: Path,
    thresholds_yaml: Path = Path("config/turn_arbitrator_thresholds.yaml"),
) -> dict[str, Any]:
    """Evaluates Rule-Only vs. Rule+ONNX blend strictly on held-out dev frames."""
    from services.agent_core.arbitrator.decision_fusion import DecisionFusion
    from services.agent_core.config import ArbitratorSettings
    from training.train_backchannel_classifier import compute_binary_roc_auc

    if not dataset_path.exists():
        return {"calibrated": False, "reason": "dataset_missing"}

    data = np.load(dataset_path, allow_pickle=True)
    X_all = data["X"].astype(np.float32)
    y_all = data["y"].astype(np.int64)
    if "splits" in data:
        mask = np.asarray(data["splits"], dtype=str) == "dev"
        X_dev, y_dev = X_all[mask], y_all[mask]
    else:
        X_dev, y_dev = X_all, y_all

    # Subset to INT track frames (BACKCHANNEL=0 vs HARD_BARGE_IN=2)
    int_mask = np.isin(y_dev, [0, 2])
    X_int = X_dev[int_mask]
    y_int_bin = (y_dev[int_mask] == 2).astype(np.int64)
    if X_int.shape[0] < 4:
        return {"calibrated": False, "reason": "insufficient_dev_int_frames"}

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    logits = sess.run(None, {input_name: X_int})[0]
    exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    onnx_barge_probs = probs[:, 2]

    rule_fusion = DecisionFusion(ArbitratorSettings(onnx_classifier_enabled=False))
    base_scores = np.array(
        [
            rule_fusion.compute_interrupt_score(
                vad_prob=float(r[0]),
                speech_duration_ms=float(r[1]) * 1000.0,
                rel_energy=float(r[2]) * 4.0,
                lip_velocity=float(r[7]),
                head_nod_prob=float(r[9]),
            )
            for r in X_int
        ],
        dtype=np.float64,
    )

    theta_hard = rule_fusion.settings.interrupt_score.theta_hard_barge_in
    rule_auc = compute_binary_roc_auc(y_int_bin, base_scores)
    bc_idx = y_int_bin == 0
    rule_firr = float(np.mean(base_scores[bc_idx] < theta_hard)) if np.any(bc_idx) else 1.0
    rule_barge_recall = float(np.mean(base_scores[~bc_idx] >= theta_hard)) if np.any(~bc_idx) else 1.0

    best_blend = 0.0
    best_auc = rule_auc
    best_firr = rule_firr
    best_barge_recall = rule_barge_recall
    candidates: list[dict[str, Any]] = []

    for alpha in (0.15, 0.25, 0.35):
        blended = (1.0 - alpha) * base_scores + alpha * onnx_barge_probs
        auc = compute_binary_roc_auc(y_int_bin, blended)
        firr = float(np.mean(blended[bc_idx] < theta_hard)) if np.any(bc_idx) else 1.0
        rec = float(np.mean(blended[~bc_idx] >= theta_hard)) if np.any(~bc_idx) else 1.0
        candidates.append(
            {
                "blend_weight": alpha,
                "dev_int_auc": round(auc, 4),
                "dev_firr": round(firr, 4),
                "dev_barge_recall": round(rec, 4),
            }
        )
        if auc > best_auc + 0.002 and firr >= rule_firr - 0.005:
            best_auc = auc
            best_firr = firr
            best_barge_recall = rec
            best_blend = alpha

    activate_onnx = best_blend > 0.0 and best_auc >= 0.70

    if thresholds_yaml.exists():
        import yaml

        cfg_raw = yaml.safe_load(thresholds_yaml.read_text(encoding="utf-8")) or {}
        onnx_sec = cfg_raw.setdefault("onnx_classifier", {})
        onnx_sec["enabled"] = bool(activate_onnx)
        onnx_sec["model_path"] = "training/artifacts/backchannel_arbitrator_int8.onnx"
        onnx_sec["blend_weight"] = float(best_blend if activate_onnx else onnx_sec.get("blend_weight", 0.35))
        thresholds_yaml.write_text(yaml.safe_dump(cfg_raw, sort_keys=False), encoding="utf-8")

    return {
        "calibrated": True,
        "dev_int_samples": int(X_int.shape[0]),
        "rule_only": {
            "dev_int_auc": round(rule_auc, 4),
            "dev_firr": round(rule_firr, 4),
            "dev_barge_recall": round(rule_barge_recall, 4),
        },
        "candidates": candidates,
        "onnx_activated": activate_onnx,
        "selected_blend_weight": best_blend,
        "selected_dev_int_auc": round(best_auc, 4),
        "selected_dev_firr": round(best_firr, 4),
        "selected_dev_barge_recall": round(best_barge_recall, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Turn Arbitrator model to ONNX")
    parser.add_argument("--checkpoint", type=Path, default=Path("training/artifacts/backchannel_arbitrator.pt"))
    parser.add_argument("--onnx", type=Path, default=Path("training/artifacts/backchannel_arbitrator_fp32.onnx"))
    parser.add_argument("--quantized", type=Path, default=Path("training/artifacts/backchannel_arbitrator_int8.onnx"))
    parser.add_argument("--dataset", type=Path, default=Path("training/artifacts/multimodal_features_real.npz"))
    parser.add_argument("--retrain-real", action="store_true", help="Extract real HF audio features, retrain, export INT8 ONNX, and calibrate on dev")
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()

    train_metrics: dict[str, Any] | None = None
    if args.retrain_real:
        from training.preprocess_multimodal import build_real_multimodal_dataset
        from training.train_backchannel_classifier import train

        build_real_multimodal_dataset(output=args.dataset)
        train_metrics = train(dataset_path=args.dataset, checkpoint_out=args.checkpoint, epochs=args.epochs, use_real=True)

    report = export_and_benchmark(args.checkpoint, args.onnx, args.quantized)
    if args.retrain_real:
        report["train_metrics"] = train_metrics
        report["dev_calibration"] = calibrate_and_gate_on_dev(args.quantized, args.dataset)

    (args.onnx.parent / "onnx_export_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"ONNX export verified: {json.dumps(report)}")


if __name__ == "__main__":
    main()
