# EdgeVision-Context

Reusable PyTorch attention layers and edge-ready models for **fine-grained visual condition monitoring**: detecting spoilage in produce and engagement in classrooms from cameras, on constrained hardware.

## Layers

All layers are drop-in `nn.Module`s with residual outputs, so they can be inserted into pretrained backbones without destroying them at initialisation.

| Layer | Input | What it does |
|---|---|---|
| `TDA` — Texture Degradation Attention | `(B, C, H, W)` | Builds a texture-degradation map from high-frequency energy (Laplacian), local contrast and deviation from surrounding context, then gates features spatially and per channel. Returns the map for visualisation. |
| `MCSCAM` — Multi-Scale Contextual Spoilage Attention | `(B, C, H, W)` | Parallel dilated depthwise branches (1, 2, 4, 8) plus global context; a per-pixel softmax picks the right scale, so small specks and large patches are both handled. |
| `TEMAM` — Temporal Engagement Memory Attention | `(B, T, D)` | GRU memory over frame features plus multi-head attention from the latest state with a learned recency bias; robust to momentary blinks and glances. |
| `GCCA` — Graph-based Contextual Classroom Attention | `(B, N, D)` + positions | Graph attention over students within a radius (distance-weighted) plus a class-level context vector. |

```python
import torch
from edgevision import TDA, MCSCAM

x = torch.randn(8, 128, 28, 28)
x, texture_map = TDA(128)(x, return_map=True)
x, scale_weights = MCSCAM(128)(x, return_scale_weights=True)
```

## Models

| Model | Task | Notes |
|---|---|---|
| `AFRMCSANet` | Fruit freshness (fresh / rotten, or multi-class) | Depthwise-separable backbone + TDA (stage 2) + MC-SCAM (stage 3) + Adaptive Freshness Refinement head (gated fusion of multi-stage features). About **1.1 M parameters** at width 1.0, versus 57 M for AlexNet and 129 M for VGG-11. |
| `TEMAMGCCANet` | Per-student engagement level from a classroom clip | Shared frame encoder → TEMAM over time → GCCA across students → classifier (4 levels by default, as in DAiSEE). |
| `vgg11_bn`, `alexnet` | Baselines | Standard architectures for comparison. |

## Install

```bash
pip install -e .              # layers and models (torch)
pip install -e ".[data]"      # + torchvision for ImageFolder datasets
pip install -e ".[edge]"      # + ONNX export / ONNX Runtime inference
```

## Benchmark

Arrange a freshness dataset as `data/train/<class>/…` and `data/test/<class>/…`, then:

```bash
python benchmarks/freshness_benchmark.py --data data --epochs 15
```

This trains AFR-MCSA-Net, VGG-11 and AlexNet with the same recipe and writes accuracy, macro-F1, parameters, model size and CPU latency to `benchmarks/freshness_results.csv`, and checkpoints to `checkpoints/`. `--synthetic` runs a quick smoke test with no data.

## Edge deployment

```bash
python tools/export_onnx.py --model afr_mcsa_net --weights checkpoints/afr_mcsa_net.pt --out afr.onnx --quantize
python tools/infer.py --onnx afr.int8.onnx --classes fresh rotten apple.jpg
```

## Model zoo

Pre-trained weights will be published as GitHub release assets once trained on the public datasets, with the exact dataset, split and results for each. Until then, use the benchmark script above to train your own; it saves checkpoints in the format `tools/infer.py` expects.

## Related publications

The layers package ideas from the author's work on student-engagement detection (TEMAM-GCCA-Net, Paper #6) and fruit-freshness classification (AFR-MCSA-Net, Paper #10). This repository is an independent implementation of the modules as described above; it is not guaranteed to match every architectural detail or reported number in the papers. Paper citations will be added here.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

## License

MIT
