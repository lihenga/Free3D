# Free3D Implementation Notes and Scope

## Method Alignment

This reference implementation follows the revised manuscript (*Training 3D Interactive Segmentation without Manually Annotated 3D Masks*, *The Visual Computer*) and its architecture specification (`FAC`: `256 + 256 + 32 -> 544 -> 256`; sparse inverted-residual `IR` encoder). The retained `easy3d/` package provides the shared two-way transformer decoder and implicit click-fusion interface.

| Manuscript Component | Code Location | Implementation Summary |
|---|---|---|
| Pixel-aligned mask lifting | `free3d/pseudo.py` | Pairs valid coordinates and binary masks on the same pixels, retaining both foreground and background |
| Teacher configuration (SAM ViT-H, MoGe-2) | `configs/free3d.yaml`, `scripts/build_pseudo.py` | SAM automatic mask generator; MoGe-2 (`resolution_level=9`, `fp16`, `apply_mask=True`, `force_projection=True`) |
| Valid-frame filtering and stride-100 sampling | `scripts/build_pseudo.py` | Numeric frame sorting per scene; RGB, pose, and intrinsics validation before stride sampling |
| Reference-free export logging | `scripts/build_pseudo.py`, `free3d/pseudo.py` | Exporter never reads reference masks; records mutually exclusive rejection reasons per entry |
| Five-stage sparse U-Net | `free3d/encoder.py` | Channel widths `32, 64, 128, 256, 512` with stride-2 sparse downsampling and exact inverse upsampling |
| `7 × 7 × 7` depthwise IR block | `InvertedResidual` (`free3d/encoder.py`, `free3d/sparse.py`) | Channel-wise `7 × 7 × 7` sparse convolution, LayerNorm, `4×` linear expansion, GELU, linear projection, layer scaling, residual connection |
| Feature-aware click encoding (FAC) | `free3d/model.py:decode` | Concatenates 256-D positional encoding, 256-D polarity embedding, and 32-D shallow voxel feature; projects `544 -> 256` |
| Decoder and implicit fusion | `easy3d/model/decoder.py`, `free3d/model.py` | Shared two-way transformer with optional key padding mask; mask logit is `(q_+ - q_-)^T h_v` |
| Invalid clicks and point mapping | `free3d/model.py`, `free3d/data.py` | Masks invalid click tokens in attention; holds prior prediction for completed queries; inverse voxel index recovers per-point predictions |
| Largest-error click simulation | `free3d/clicks.py` | Separate FP and FN deepest-interior maximization; FP preferred on exact ties, lowest voxel index within a set |
| Multi-step loss | `free3d/model.py:forward` | Per-step BCE + Dice over valid voxels, averaged across the click budget |
| Training & ablation switches | `scripts/train_free3d.py` | 1,024 epochs, 4 queries/GPU, AdamW, PolyLR (`0.9`), fp16, eight fixed seeds, `--ir 0/1 --fac 0/1` |
| Evaluation & statistical aggregation | `free3d/evaluation.py`, `scripts/summarize_free3d.py` | Explicit object manifests, object-macro IoU, sample seed SD (`ddof=1`), 10,000-resample cluster bootstrap, paired seed *t* intervals |
| Online user inference | `free3d/model.py`, `scripts/infer_free3d.py` | Requires only point cloud XYZ/RGB and metric-space clicks; no teachers or ground truth at inference |

## Documented Reference Defaults

Certain implementation choices not uniquely fixed by the architecture diagram or historical logs are exposed explicitly as defaults in this release:

- **Encoder structure:** `block_reps=2` per stage, `expansion=4`, `layer_scale=1e-6`, linear skip projections (`2C -> C`), output LayerNorm + ReLU, and learned kernel-2 stride-2 downsampling / inverse upsampling.
- **Parameter count:** The default reconstructed model has **14,043,392** trainable parameters, compared with **13,886,720** parameters for the model timed and evaluated in the manuscript (a difference of 156,672 parameters). Both counts are documented in the manuscript and Online Resource 1.
- **Voxelization:** Input features are normalized XYZ + RGB (`[-1, 1]`). Voxel colors average constituent points; voxel masks deterministically take the last valid point in input order.
- **Positional encoding and FAC:** Harmonic encoding uses `2^[0..11]` sin/cos (`72 -> 256`); polarity embeddings cover negative (`0`), positive (`1`), and invalid (`2`). FAC uses the raw 32-channel shallow voxel feature prior to decoder projection.
- **Click policies:** `largest_error` computes exact nearest distance to the complement separately for FP and FN (FP preferred on ties). `boundary` selects the error voxel closest to its complement; `random` samples uniformly from `FP ∪ FN`. When no eligible error or complement exists, an invalid click token (`2`) is emitted.
- **Reference-free export checks:** Checked in order: technical/runtime completion → PointMap support → coordinate/lifting validity → voxel support (at least `min_voxels=1` foreground voxel, at least 2 occupied voxels, and both point-level and voxel-level background support) → image-border contact or frame coverage `> 0.60` → foreground fragmentation (26-neighbor connectivity by default; 6-neighbor configurable).
- **Pose and bounds:** Uses dataset-provided camera-to-scene poses without fitting registration or scale to reference geometry; optional scene bounds are read from the frame manifest.
- **Sparse backend:** The default `torch` backend evaluates sparse convolutions strictly on occupied sites and supports CPU, CUDA, and HIP. Because `spconv` requires `groups == 1`, enabling `backend: spconv` accelerates full-channel submanifold convolutions on NVIDIA CUDA while retaining the exact depthwise reference implementation.

## Release Scope

- This repository provides source code, configuration files, and synthetic functional checks. Benchmark datasets, generated pseudo-labels, original object/frame ID manifests, trained checkpoints, and raw experiment logs are not bundled.
- Supplementary analyses outside the independent-frame main pipeline—including temporal association, pose-aware track fusion, reference-based quality auditing, and the human pilot UI—are not part of this core implementation release.
- The original `easy3d/` baseline path is preserved; the shared `TwoWayTransformer` adds only an optional, backward-compatible `clicks_padding_mask` argument.

## References

- [Segment Anything automatic mask generator](https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/automatic_mask_generator.py)
- [MoGe-2 inference interface](https://github.com/microsoft/MoGe/blob/main/moge/model/v2.py)
- [spconv sparse convolution implementation](https://github.com/traveller59/spconv/blob/master/spconv/pytorch/conv.py)
