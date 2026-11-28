"""Explicit object manifests and deterministic voxel-to-point correspondence."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def read_manifest(path):
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".jsonl":
            records = [json.loads(line) for line in stream if line.strip()]
        else:
            records = json.load(stream)
    if not isinstance(records, list) or not records:
        raise ValueError("Manifest must be a nonempty list of frame/scene records")
    seen = set()
    for record in records:
        if not all(key in record for key in ("scene_id", "sample", "object_ids")):
            raise ValueError("Each record needs scene_id, sample and explicit object_ids")
        if not record["object_ids"] or len(set(map(str, record["object_ids"]))) != len(record["object_ids"]):
            raise ValueError("Object IDs must be nonempty and unique within a sample")
        for object_id in record["object_ids"]:
            key = (record["scene_id"], record["sample"], str(object_id))
            if key in seen:
                raise ValueError(f"Duplicate manifest object: {key}")
            seen.add(key)
    return records


def load_sample(path):
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as saved:
            points, colors = saved["points"].copy(), saved["colors"].copy()
            valid = saved["valid"].astype(bool) if "valid" in saved else np.ones(len(points), bool)
            if "masks" in saved:
                masks = saved["masks"].astype(bool)
                ids = saved["object_ids"].astype(str).tolist() if "object_ids" in saved else list(map(str, range(len(masks))))
            else:
                labels = saved["instance_ids"]
                valid &= labels != -1
                ids = list(map(str, np.unique(labels[valid])))
                masks = np.array([labels.astype(str) == key for key in ids])
    elif path.suffix == ".ply":
        from plyfile import PlyData
        vertices = PlyData.read(path)["vertex"]
        points = np.column_stack([vertices[key] for key in ("x", "y", "z")])
        names = vertices.data.dtype.names
        color_keys = ("R", "G", "B") if "R" in names else ("red", "green", "blue")
        colors = np.column_stack([vertices[key] for key in color_keys])
        labels = np.asarray(vertices["label"])
        valid = labels != -1
        ids = list(map(str, np.unique(labels[valid])))
        masks = np.array([labels.astype(str) == key for key in ids])
    else:
        raise ValueError(f"Unsupported point-cloud format: {path.suffix}")
    if np.issubdtype(colors.dtype, np.integer):
        colors = colors.astype(np.float32) / 255
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError(f"Expected points/colors of shape [P,3]: {path}")
    if masks.shape != (len(ids), len(points)) or len(set(ids)) != len(ids):
        raise ValueError(f"Invalid masks/object IDs: {path}")
    if valid.shape != (len(points),) or len(points) == 0 or not valid.any():
        raise ValueError(f"Missing valid point support: {path}")
    if not np.isfinite(points).all() or not np.isfinite(colors).all() or (colors < 0).any() or (colors > 1).any():
        raise ValueError(f"Nonfinite geometry or RGB outside [0,1]: {path}")
    return points.astype(np.float32), colors.astype(np.float32), masks, ids, valid


def voxelize(points, colors, masks, valid=None, voxel_size=0.05, max_scene_size=40.0):
    points = torch.as_tensor(points, dtype=torch.float32)
    colors = torch.as_tensor(colors, dtype=torch.float32)
    masks = torch.as_tensor(masks, dtype=torch.bool)
    valid = torch.ones(len(points), dtype=torch.bool) if valid is None else torch.as_tensor(valid, dtype=torch.bool)
    if len(points) == 0 or not torch.isfinite(points).all() or not torch.isfinite(colors).all():
        raise ValueError("Voxelization requires finite nonempty inputs")
    if voxel_size <= 0 or max_scene_size <= 0:
        raise ValueError("Voxel size and normalization scale must be positive")
    quantized = torch.floor((points - points.min(0).values) / voxel_size).long()
    coords, inverse = torch.unique(quantized, dim=0, return_inverse=True)
    count = len(coords)
    # Last valid point in input order, matching the intended overwrite rule of
    # the supplied Easy3D loader while avoiding duplicate-index scatter races.
    representative = torch.full((count,), -1, dtype=torch.long)
    point_ids = torch.arange(len(points))
    representative.scatter_reduce_(0, inverse[valid], point_ids[valid], reduce="amax", include_self=True)
    voxel_valid = representative >= 0
    voxel_masks = masks[:, representative.clamp_min(0)] & voxel_valid[None]
    voxel_colors = torch.zeros((count, 3)).index_add_(0, inverse, colors)
    voxel_colors /= torch.bincount(inverse, minlength=count)[:, None]
    features = torch.cat([coords.float() / (max_scene_size / voxel_size), voxel_colors * 2 - 1], -1)
    return {"voxel_coords": coords.float(), "voxel_features": features,
            "voxel_valid": voxel_valid, "query_gt_voxel_mask": voxel_masks,
            "point_voxel_id": inverse, "point_valid": valid,
            "query_gt_point_mask": masks & valid[None], "point_origin": points.min(0).values}


class Free3DDataset(Dataset):
    def __init__(self, manifest, voxel_size=0.05, max_scene_size=40.0,
                 num_query=4, is_training=False):
        self.manifest = Path(manifest)
        self.records = read_manifest(self.manifest)
        self.voxel_size, self.max_scene_size = voxel_size, max_scene_size
        self.num_query, self.is_training = num_query, is_training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = Path(record["sample"])
        path = path if path.is_absolute() else self.manifest.parent / path
        points, colors, masks, ids, valid = load_sample(path)
        lookup = {key: i for i, key in enumerate(ids)}
        selected = [lookup[str(key)] for key in record["object_ids"]]
        if self.is_training:
            selected = [selected[i] for i in torch.randperm(len(selected))[:self.num_query].tolist()]
            # Inherit the base model's Z-up rotation, flip, affine/color jitter.
            transform = torch.eye(3) + torch.randn(3, 3) * 0.1
            transform[0, 0] *= 2 * torch.randint(2, ()).item() - 1
            angle = torch.rand(()) * (2 * torch.pi)
            rotation = torch.tensor([[angle.cos(), angle.sin(), 0], [-angle.sin(), angle.cos(), 0], [0, 0, 1]])
            points = torch.as_tensor(points) @ transform @ rotation
            colors = (torch.as_tensor(colors) + torch.randn(3) * 0.1).clamp(0, 1)
        batch = voxelize(points, colors, masks[selected], valid, self.voxel_size, self.max_scene_size)
        if not batch["query_gt_voxel_mask"].any(1).all():
            raise ValueError(f"Object vanished after voxelization in {record['sample']}; record exclusion before evaluation")
        batch.update({"scene_name": record["scene_id"], "cluster_id": record.get("cluster_id", record["scene_id"]),
                      "sample_name": record["sample"], "object_ids": [ids[i] for i in selected]})
        return batch

    @staticmethod
    def collate_fn(batch):
        if len(batch) != 1:
            raise ValueError("Free3D uses one frame/scene per device")
        return batch[0]
