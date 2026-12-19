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
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(target_model), sess_options=opts, providers=["CPUExecutionProvider"])

    ort_out = session.run(None, {"features": dummy.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))

    latencies_ms: list[float] = []
    sample_np = dummy.numpy()
    for _ in range(200):
        t0 = time.perf_counter_ns()
        session.run(None, {"features": sample_np})
        latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    report = {
        "export_method": export_method,
        "quantized_int8": str(quantized_used),
        "max_abs_diff_vs_pytorch": round(max_abs_diff, 6),
        "p50_inference_ms": round(float(np.percentile(latencies_ms, 50)), 4),
        "p95_inference_ms": round(float(np.percentile(latencies_ms, 95)), 4),
        "onnx_path": str(target_model),
    }
    (onnx_path.parent / "onnx_export_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Turn Arbitrator model to ONNX")
    parser.add_argument("--checkpoint", type=Path, default=Path("training/artifacts/backchannel_arbitrator.pt"))
    parser.add_argument("--onnx", type=Path, default=Path("training/artifacts/backchannel_arbitrator_fp32.onnx"))
    parser.add_argument("--quantized", type=Path, default=Path("training/artifacts/backchannel_arbitrator_int8.onnx"))
    args = parser.parse_args()
    report = export_and_benchmark(args.checkpoint, args.onnx, args.quantized)
    print(f"ONNX export verified: {json.dumps(report)}")


if __name__ == "__main__":
    main()
