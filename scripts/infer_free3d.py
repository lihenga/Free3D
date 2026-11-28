"""Inference from XYZ/RGB and explicit metric-space user clicks, with no GT masks."""

import argparse
import json

import numpy as np
import torch

from free3d.data import voxelize
from free3d.runtime import build_model, load_checkpoint, load_config, to_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="NPZ with points [P,3] and colors [P,3]")
    parser.add_argument("--clicks", required=True, help='JSON: {"coords": [[[x,y,z],...]], "labels": [[1,0,...]]}')
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    cfg = load_config(args.config)
    model = build_model(cfg).to(args.device).eval()
    load_checkpoint(model, args.checkpoint, args.device)
    with np.load(args.input, allow_pickle=False) as sample:
        points, colors = sample["points"], sample["colors"]
    if np.issubdtype(colors.dtype, np.integer):
        colors = colors.astype(np.float32) / 255
    batch = voxelize(points, colors, np.zeros((0, len(points)), bool),
                      voxel_size=cfg["data"]["voxel_size"], max_scene_size=cfg["data"]["max_scene_size"])
    batch = to_device(batch, args.device)
    with open(args.clicks, encoding="utf-8") as stream:
        clicks = json.load(stream)
    coords = torch.as_tensor(clicks["coords"], dtype=torch.float32, device=args.device)
    labels = torch.as_tensor(clicks["labels"], dtype=torch.long, device=args.device)
    voxel_click_coords = (coords - batch["point_origin"]) / cfg["data"]["voxel_size"]
    with torch.no_grad():
        encoded = model.encode(batch["voxel_coords"], batch["voxel_features"])
        logits = model.predict(encoded, voxel_click_coords, labels)[:, batch["point_voxel_id"]]
    np.savez_compressed(args.output, probabilities=logits.sigmoid().cpu().numpy(), masks=(logits > 0).cpu().numpy())


if __name__ == "__main__":
    main()
