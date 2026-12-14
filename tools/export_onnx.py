"""Export a trained model to ONNX for edge runtimes (ONNX Runtime, TensorRT,
OpenVINO), optionally with dynamic int8 quantisation.

    python tools/export_onnx.py --model afr_mcsa_net --weights checkpoints/afr_mcsa_net.pt \
        --num-classes 2 --out afr_mcsa_net.onnx [--quantize]
"""
import argparse

import torch

from edgevision.models import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="afr_mcsa_net")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--num-classes", type=int, default=2)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--out", default="model.onnx")
    ap.add_argument("--quantize", action="store_true", help="also write an int8 model (needs onnxruntime)")
    args = ap.parse_args()

    model = build_model(args.model, num_classes=args.num_classes).eval()
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    dummy = torch.rand(1, 3, args.size, args.size)
    torch.onnx.export(model, dummy, args.out, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    print(f"wrote {args.out}")
    if args.quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q_out = args.out.replace(".onnx", ".int8.onnx")
        quantize_dynamic(args.out, q_out, weight_type=QuantType.QInt8)
        print(f"wrote {q_out}")


if __name__ == "__main__":
    main()
