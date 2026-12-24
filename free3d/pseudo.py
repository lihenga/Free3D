"""Reference-free pixel-aligned SAM mask / MoGe-2 PointMap lifting."""

import numpy as np


def lift_masks(rgb, pointmap, masks, valid=None, camera_to_scene=None, bounds=None):
    rgb, pointmap, masks = np.asarray(rgb), np.asarray(pointmap), np.asarray(masks, dtype=bool)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or pointmap.shape != rgb.shape:
        raise ValueError("RGB and PointMap must be pixel-aligned [H,W,3]")
    if masks.ndim != 3 or masks.shape[1:] != rgb.shape[:2]:
        raise ValueError("SAM masks must have shape [M,H,W]")
    support = np.isfinite(pointmap).all(-1)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != support.shape:
            raise ValueError("PointMap validity shape mismatch")
        support &= valid
    # Mask nonfinite values before any matrix product; rejected points never
    # become valid through a pose transform.
    transformed = np.where(support[..., None], pointmap, 0).astype(np.float32)
    if camera_to_scene is not None:
        pose = np.asarray(camera_to_scene)
        if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
            raise ValueError("camera_to_scene must be a finite homogeneous 4x4 pose")
        transformed = transformed @ pose[:3, :3].T + pose[:3, 3]
    if bounds is not None:
        bounds = np.asarray(bounds)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[0] > bounds[1]).any():
            raise ValueError("Scene bounds must be finite [min,max] XYZ")
        support &= ((transformed >= bounds[0]) & (transformed <= bounds[1])).all(-1)
    pixel_ids = np.flatnonzero(support.reshape(-1))
    return {"points": transformed[support].astype(np.float32), "colors": rgb[support],
            "masks": masks[:, support], "pixel_ids": pixel_ids,
            "valid_ratio": float(support.mean())}


def proposal_support(mask, points, voxel_size=0.05, min_voxels=1,
                     mask_2d=None, max_frame_fraction=0.6, reject_border=True,
                     reject_disconnected=True, connectivity=26):
    """Basic export validity; diagnostic reference annotations are never read."""
    if not len(points) or not mask.any():
        return "invalid_pointmap_support"
    quantized = np.floor((points - points.min(0)) / voxel_size).astype(np.int64)
    occupied, inverse = np.unique(quantized, axis=0, return_inverse=True)
    representative = np.full(len(occupied), -1, np.int64)
    np.maximum.at(representative, inverse, np.arange(len(points)))
    # Use exactly the student's last-valid-point label rule. A tiny foreground
    # overwritten by background in the same voxel is an export rejection.
    foreground = occupied[mask[representative]]
    if len(foreground) < min_voxels or len(occupied) < 2:
        return "insufficient_voxel_support"
    if mask.all() or len(foreground) == len(occupied):
        return "insufficient_voxel_support"
    if mask_2d is not None:
        border = mask_2d[0].any() or mask_2d[-1].any() or mask_2d[:, 0].any() or mask_2d[:, -1].any()
        if (reject_border and border) or mask_2d.mean() > max_frame_fraction:
            return "border_or_frame_coverage"
    if reject_disconnected and len(foreground) > 1:
        # The manuscript does not fix adjacency; 26-neighbor connectivity is
        # the explicit reconstruction default (configurable to 6 neighbors).
        if connectivity not in (6, 26):
            raise ValueError("Voxel connectivity must be 6 or 26")
        from scipy.spatial import cKDTree
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        pairs = cKDTree(foreground).query_pairs(1, p=1 if connectivity == 6 else np.inf, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(foreground), len(foreground)))
        count = connected_components(graph, directed=False, return_labels=False)
        if count > 1:
            return "fragmented_components"
    return None
