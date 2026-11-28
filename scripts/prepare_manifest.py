"""Adapt released AGILE3D *_obj_* split lists without randomizing evaluation objects."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from free3d.data import load_sample, voxelize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--clusters", help="JSON mapping scene IDs to room/sequence/scene cluster IDs")
    parser.add_argument("--check", action="store_true", help="Validate input support before any model runs and record exclusions")
    args = parser.parse_args()
    root, output = Path(args.data_root).resolve(), Path(args.output).resolve()
    with (root / f"{args.split}_list.json").open(encoding="utf-8") as stream:
        split = json.load(stream)
    clusters = json.loads(Path(args.clusters).read_text(encoding="utf-8")) if args.clusters else {}
    scenes = defaultdict(list)
    for key in split:
        if "_obj_" not in key:
            raise ValueError(f"Expected released scene_obj_instance identifier; found {key}")
        scene, instance = key.rsplit("_obj_", 1)
        if instance in scenes[scene]:
            raise ValueError(f"Duplicate object {key}")
        scenes[scene].append(instance)
    output.parent.mkdir(parents=True, exist_ok=True)
    records, exclusions = [], []
    for scene, instances in sorted(scenes.items()):
        path = root / "scans" / f"{scene}.ply"
        retained = instances
        if args.check:
            try:
                points, colors, masks, ids, valid = load_sample(path)
            except (OSError, ValueError) as error:
                exclusions.extend({"scene_id": scene, "object_id": instance, "reason": "unreadable_input", "detail": str(error)} for instance in instances)
                continue
            retained = []
            for instance in instances:
                if instance not in ids:
                    exclusions.append({"scene_id": scene, "object_id": instance, "reason": "unresolved_instance_mapping"})
                    continue
                batch = voxelize(points, colors, masks[[ids.index(instance)]], valid)
                if not batch["query_gt_voxel_mask"].any():
                    exclusions.append({"scene_id": scene, "object_id": instance, "reason": "no_voxel_support"})
                    continue
                retained.append(instance)
        if retained:
            records.append({"scene_id": scene, "cluster_id": clusters.get(scene, scene), "sample": str(path), "object_ids": retained})
    output.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    output.with_suffix(".exclusions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in exclusions), encoding="utf-8")
    print(json.dumps({"scenes": len(records), "objects": sum(len(row["object_ids"]) for row in records), "excluded": len(exclusions)}))


if __name__ == "__main__":
    main()
