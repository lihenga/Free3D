"""Object macro IoU; uncertainty resamples scenes/rooms/sequences, not objects."""

import numpy as np
import torch

from free3d.runtime import to_device


@torch.no_grad()
def evaluate(model, dataset, device, query_chunk=4):
    model.eval()
    if query_chunk < 1:
        raise ValueError("query_chunk must be positive")
    rows = []
    for index in range(len(dataset)):
        batch = to_device(dataset[index], device)
        ids = batch["object_ids"]
        for start in range(0, len(ids), query_chunk):
            stop = start + query_chunk
            part = dict(batch)
            for key in ("query_gt_voxel_mask", "query_gt_point_mask"):
                part[key] = batch[key][start:stop]
            _, _, prediction = model(part, return_predictions=True)
            for offset, object_id in enumerate(ids[start:stop]):
                curve = prediction["point_iou"][offset].cpu().tolist()
                rows.append({"scene_id": batch["scene_name"], "sample": batch["sample_name"],
                             "cluster_id": batch["cluster_id"], "object_id": object_id,
                             "iou": curve, "click_labels": prediction["click_labels"][offset].cpu().tolist()})
    return rows


def cluster_interval(values, clusters, resamples=10000, seed=17):
    values = np.asarray(values, dtype=np.float64)
    clusters = np.asarray(clusters)
    unique = np.unique(clusters)
    if len(values) == 0 or len(values) != len(clusters) or resamples < 1:
        raise ValueError("Bootstrap needs nonempty aligned observations and positive resamples")
    sums = np.stack([values[clusters == cluster].sum(0) for cluster in unique])
    counts = np.array([(clusters == cluster).sum() for cluster in unique])
    rng = np.random.default_rng(seed)
    estimates = []
    # Bound allocation for large manifests/resample counts.
    for start in range(0, resamples, 256):
        ids = rng.integers(0, len(unique), size=(min(256, resamples - start), len(unique)))
        numerator = sums[ids].sum(1)
        denominator = counts[ids].sum(1)
        estimates.append(numerator / denominator.reshape((-1,) + (1,) * (values.ndim - 1)))
    return np.quantile(np.concatenate(estimates), [0.025, 0.975], axis=0).tolist()
