import argparse
import json
from pathlib import Path

import numpy as np
import torch

from free3d.data import Free3DDataset
from free3d.evaluation import cluster_interval, evaluate
from free3d.runtime import build_model, file_sha256, load_checkpoint, load_config, seed_everything


def main():
    parser = argparse.ArgumentParser(description="Evaluate each explicitly listed object exactly once")
    parser.add_argument("config")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--policy", choices=["largest_error", "boundary", "random"])
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.policy:
        cfg["model"]["click_policy"] = args.policy
    seed_everything(cfg["general"]["seed"])
    model = build_model(cfg).to(args.device)
    checkpoint = load_checkpoint(model, args.checkpoint, args.device)
    if "config" in checkpoint:
        cfg["general"]["seed"] = checkpoint["config"]["general"]["seed"]
        seed_everything(cfg["general"]["seed"])
        actual = dict(checkpoint["config"]["model"])
        expected = dict(cfg["model"])
        actual.pop("click_policy", None)
        expected.pop("click_policy", None)
        if actual != expected:
            raise ValueError("Evaluation architecture differs from checkpoint config")
    dataset = Free3DDataset(args.manifest, cfg["data"]["voxel_size"], cfg["data"]["max_scene_size"])
    rows = evaluate(model, dataset, args.device, cfg["data"]["num_query"])
    curve = np.array([row["iou"] for row in rows])
    report = {"seed": cfg["general"]["seed"], "objects": len(rows), "iou": curve.mean(0).tolist(),
              "cluster_95ci": cluster_interval(curve, [row["cluster_id"] for row in rows], args.bootstrap),
              "checkpoint_sha256": file_sha256(args.checkpoint), "manifest_sha256": file_sha256(args.manifest),
              "click_policy": cfg["model"]["click_policy"], "unit": "object macro, IoU in [0,1]"}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            row["seed"] = cfg["general"]["seed"]
            stream.write(json.dumps(row) + "\n")
    output.with_suffix(".summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
