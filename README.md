<h1 align="center">Free3D</h1>
<h3 align="center">Training 3D Interactive Segmentation without Manually Annotated 3D Masks</h3>

<p align="center">
  Hengyuan Zhang &nbsp;·&nbsp; Qingzeng Song &nbsp;·&nbsp; Yongjiang Xue<br>
  School of Computer Science and Technology, Tiangong University, Tianjin, China
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#training">Training</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#citation">Citation</a>
</p>

Code for **Free3D**, a framework for training click-driven 3D interactive segmentation models without newly collected dense manual 3D instance masks.

## Overview

Free3D combines pretrained 2D segmentation and monocular geometry to build supervision for an interactive 3D model. At inference time, users refine a point-cloud object mask through positive and negative clicks.

The framework consists of three stages:

1. **Automatic pseudo-label construction.** SAM predicts class-agnostic masks and MoGe-2 predicts pixel-aligned PointMaps from the same RGB frame. Valid pixels are lifted into a point cloud with binary object labels, retaining both foreground and background.
2. **Interactive learning.** An error-driven simulator produces positive clicks in missed foreground regions and negative clicks in over-segmented background regions. Binary cross-entropy and Dice losses are averaged over the interaction sequence.
3. **Click-conditioned segmentation.** A sparse inverted-residual encoder extracts multiscale features. Feature-aware click (FAC) encoding combines position, polarity, and the feature sampled at the clicked voxel. A two-way transformer and implicit click fusion predict the object mask.

SAM and MoGe-2 are used **offline** to construct training supervision. Online segmentation uses the trained interactive model and user clicks.

### Architecture

- **Sparse encoder:** a U-Net hierarchy with channels `32 / 64 / 128 / 256 / 512`.
- **Inverted-residual blocks:** `7 × 7 × 7` depthwise sparse convolution, LayerNorm, channel expansion, GELU, projection, layer scaling, and a residual connection.
- **FAC:** concatenate a 256-dimensional positional embedding, a 256-dimensional polarity embedding, and a 32-dimensional sampled voxel feature; project the resulting 544-dimensional token to the 256-dimensional decoder width.
- **Decoder:** the two-way transformer and implicit click-fusion interface inherited from Easy3D.

## Results

Free3D-Pseudo is trained on the standard 1,201-scene ScanNet v2 training split. The manuscript reports 20,316 sampled keyframes and 159,605 exported pseudo instances from 171,250 teacher attempts.

Results reported in the manuscript, as IoU after five clicks (%, mean ± sample standard deviation over eight seeds):

| Evaluation dataset | Free3D-Pseudo IoU@5 |
|---|---:|
| ScanNet40 | 79.4 ± 0.47 |
| S3DIS | 84.6 ± 0.55 |
| KITTI-360 | 74.8 ± 0.84 |
| ScanNet++ | 66.7 ± 0.66 |

Evaluation uses object-uniform weighting and click budgets of 1, 2, 3, 5, and 10. S3DIS, KITTI-360, and ScanNet++ are held-out evaluation domains, with no target-domain fine-tuning.

## Installation

Use Python 3.10 or later. Install PyTorch 2.2 or later for your hardware, then install this repository:

```bash
git clone https://github.com/lihenga/Free3D.git
cd Free3D
pip install -e .
```

The default `model.backend: torch` implements sparse operations over occupied voxel coordinates and supports CPU, CUDA, and HIP. It is a reference backend for functional correctness; it is not intended to match the manuscript's A100 runtime measurements. An optional `spconv` backend accelerates full-channel submanifold convolutions on NVIDIA CUDA; depthwise convolutions retain the reference implementation. See [implementation notes](docs/reproduction.md) for backend details and reconstruction assumptions.

### Offline teacher dependencies

For pseudo-label generation, install the official SAM and MoGe packages:

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
pip install git+https://github.com/microsoft/MoGe.git
```

The configuration uses SAM ViT-H (`sam_vit_h_4b8939.pth`) and MoGe-2 (`Ruicheng/moge-2-vitl`). Place the SAM checkpoint at the path specified in `configs/free3d.yaml`. Teacher weights follow their respective projects' distribution and license terms.

This release contains source code, configurations, and functional checks. Training data, derived pseudo-labels, pretrained Free3D checkpoints, and experiment logs are not bundled.

## Data preparation

### Point-cloud manifests

Training and evaluation use JSONL manifests. Each record specifies an input frame or scene and its object IDs:

```json
{"scene_id":"scene0000_00","cluster_id":"scene0000_00","sample":"samples/frame_00000000.npz","object_ids":[0,1]}
```

Relative sample paths are resolved from the manifest directory. NPZ samples contain:

| Field | Shape | Description |
|---|---|---|
| `points` | `[P, 3]` | XYZ coordinates in meters |
| `colors` | `[P, 3]` | RGB as uint8 or floating point in `[0, 1]` |
| `masks` | `[M, P]` | Binary object masks, including background support in the input point set |
| `object_ids` | `[M]` | Object identifiers matching the manifest |
| `valid` (optional) | `[P]` | Valid-point mask |

Overlapping object masks are supported. The loader also accepts NPZ `instance_ids` or AGILE3D-style PLY files with instance labels; label `-1` denotes invalid points.

To adapt an existing AGILE3D split:

```bash
python scripts/prepare_manifest.py \
  --data-root /data/agile3d/ScanNet \
  --split val \
  --output data/benchmarks/scannet40.jsonl \
  --check
```

`--check` validates input support before model evaluation and writes an exclusion manifest. For cluster bootstrap, use scene clusters for ScanNet/ScanNet++, room clusters for S3DIS, and sequence clusters for KITTI-360. Supply `--clusters scene_to_sequence.json` when sequence grouping differs from scene IDs.

### Pseudo-label generation

Prepare a frame manifest with `scene_id`, numeric `frame_id`, and paths to `rgb`, `pose`, and `intrinsics`. Poses are 4 × 4 OpenCV camera-to-scene transforms; matrix files may be TXT or NPY. Optional scene bounds use `bounds: [[xmin,ymin,zmin],[xmax,ymax,zmax]]`.

```bash
python scripts/build_pseudo.py configs/free3d.yaml \
  --frames data/frames.jsonl \
  --output data/pseudo \
  --device cuda
```

Within each scene, frames are validated, sorted numerically, and sampled at stride 100. Use only training scenes for source construction. The output directory must be new. `--already-sampled` skips stride selection; `--cached` reads existing teacher outputs from each record's `teacher_npz` instead of executing the teachers.

## Training

Set the manifest paths in [`configs/free3d.yaml`](configs/free3d.yaml), then launch:

```bash
torchrun --standalone --nproc_per_node=4 scripts/train_free3d.py \
  configs/free3d.yaml \
  --work-dir experiments/free3d/seed17 \
  --seed 17
```

| Setting | Value |
|---|---|
| Epochs | 1,024 |
| Voxel size | 0.05 m |
| Inputs / queries per GPU | 1 / 4 |
| Optimizer | AdamW, learning rate `1e-4`, weight decay `0.05` |
| Schedule | PolyLR, power `0.9` |
| Precision | fp16 |
| Click budget | 10 |
| Seeds | `17, 29, 43, 71, 101, 131, 173, 211` |

Each invocation runs one specified seed. Checkpoints include the model, optimizer, scheduler, configuration, and random state, with a SHA256 sidecar. The final 1,024-epoch checkpoint is named `epoch_1024_final.pth`.

To resume, add `--resume /path/to/checkpoint.pth`. For component ablations, use `--ir 0/1 --fac 0/1`; the off/off setting is the internal Free3D control. The retained Easy3D baseline has its own [setup and training instructions](docs/README.easy3d.md).

## Evaluation

```bash
python scripts/evaluate_free3d.py configs/free3d.yaml \
  --checkpoint experiments/free3d/seed17/epoch_1024_final.pth \
  --manifest data/benchmarks/scannet40.jsonl \
  --output experiments/free3d/seed17/scannet40.jsonl \
  --device cuda
```

The evaluator visits every object listed in the manifest and writes per-object interaction curves. Aggregate seed runs with:

```bash
python scripts/summarize_free3d.py \
  experiments/free3d/seed*/scannet40.jsonl \
  --output experiments/free3d/scannet40.summary.json
```

The wildcard example assumes a shell that expands file globs; in PowerShell, list the input files explicitly. IoU values in exported files are in `[0, 1]`. Summaries report object-macro means, sample standard deviation across seeds (`ddof=1`), and 10,000 cluster-bootstrap resamples. Paired comparisons use `--compare` with matching seed runs and object identities. Evaluation also accepts `--policy boundary` or `--policy random`; policy definitions are documented in the implementation notes.

## Inference

Run segmentation from a point cloud and explicit user clicks, without ground-truth masks:

```bash
python scripts/infer_free3d.py configs/free3d.yaml \
  --checkpoint /path/to/checkpoint.pth \
  --input /path/to/points_rgb.npz \
  --clicks /path/to/clicks.json \
  --output prediction.npz \
  --device cuda
```

The input NPZ contains `points` and `colors`. Click coordinates use meters in the same coordinate system as the input cloud:

```json
{"coords":[[[1.2,0.4,0.8],[1.3,0.4,0.8]]],"labels":[[1,0]]}
```

Labels are `1` for positive clicks, `0` for negative clicks, and `2` for invalid clicks. Outputs contain per-point probabilities and binary masks. For interactive applications, call `encode()` once to cache scene features, then `predict()` as clicks accumulate.

## Functional checks

Small synthetic checks cover sparse operator values and gradients, IR/FAC variants, click simulation, checkpoint handling, and the training/evaluation/inference interfaces:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -v
```

## Citation

If you use Free3D, please cite the manuscript:

```bibtex
@misc{zhang2026free3d,
  title        = {Training 3D Interactive Segmentation without Manually Annotated 3D Masks},
  author       = {Zhang, Hengyuan and Song, Qingzeng and Xue, Yongjiang},
  year         = {2026},
  howpublished = {Manuscript},
  url          = {https://github.com/lihenga/Free3D}
}
```

## Acknowledgments and license

This project builds on [Easy3D](https://github.com/facebookresearch/easy3d), [SAM](https://github.com/facebookresearch/segment-anything), [MoGe-2](https://github.com/microsoft/MoGe), and the AGILE3D preprocessing interface. We thank their authors for making these resources available.

The repository retains Easy3D's original copyright notices and [license](LICENSE). Teacher models and datasets are subject to their own licenses and access terms.
