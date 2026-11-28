"""Independent-frame SAM+MoGe-2 exporter, with no reference-mask input."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from free3d.pseudo import lift_masks, proposal_support
from free3d.runtime import load_config


def read_matrix(path):
    return np.load(path, allow_pickle=False) if path.suffix == ".npy" else np.loadtxt(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--frames", required=True, help="JSONL of scene_id, frame_id, rgb, pose, intrinsics")
    parser.add_argument("--output", required=True, help="New output directory; existing directories are refused")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cached", action="store_true", help="Read teacher_npz points/masks instead of running teachers")
    parser.add_argument("--already-sampled", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    settings = cfg["teacher"]
    if settings["min_voxels"] < 1 or not 0 < settings["max_frame_fraction"] <= 1:
        raise ValueError("Invalid proposal support/coverage thresholds")
    source = Path(args.frames)
    root = source.parent
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError("No input frame records")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "samples").mkdir()
    log_path = output / "export_log.jsonl"

    def log(**row):
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")

    def resolve(value):
        path = Path(value)
        return path if path.is_absolute() else root / path

    scenes = defaultdict(list)
    identities = set()
    for record in records:
        identity = (str(record["scene_id"]), int(record["frame_id"]))
        if identity in identities:
            raise ValueError(f"Duplicate source frame {identity}")
        identities.add(identity)
        scenes[identity[0]].append(record)
    selected = []
    for scene in sorted(scenes):
        valid_frames = []
        for record in sorted(scenes[scene], key=lambda item: int(item["frame_id"])):
            try:
                with Image.open(resolve(record["rgb"])) as image:
                    image.convert("RGB").load()
                pose, intrinsics = read_matrix(resolve(record["pose"])), read_matrix(resolve(record["intrinsics"]))
                if pose.shape != (4, 4) or intrinsics.shape not in ((3, 3), (4, 4)):
                    raise ValueError("Invalid pose/intrinsics shape")
                if not np.isfinite(pose).all() or not np.isfinite(intrinsics).all():
                    raise ValueError("Nonfinite pose/intrinsics")
                if not np.allclose(pose[3], [0, 0, 0, 1]):
                    raise ValueError("Invalid homogeneous pose")
            except (OSError, ValueError, KeyError) as error:
                log(stage="frame_validity", scene_id=scene, frame_id=record["frame_id"], status="dropped", reason=str(error))
                continue
            valid_frames.append(record)
        stride = 1 if args.already_sampled else settings["frame_stride"]
        if stride < 1:
            raise ValueError("frame_stride must be positive")
        selected.extend(valid_frames[::stride])
    (output / "sampled_frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in selected), encoding="utf-8")
    if not args.cached:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        from moge.model.v2 import MoGeModel
        sam = sam_model_registry[settings["sam_model"]](checkpoint=settings["sam_checkpoint"]).to(args.device).eval()
        generator = SamAutomaticMaskGenerator(sam, **settings["sam"])
        moge = MoGeModel.from_pretrained(settings["moge_model"]).to(args.device).eval()
    attempts = exported = frame_failures = 0
    manifest = output / "train.jsonl"
    manifest.touch()
    for serial, record in enumerate(selected):
        identity = {"scene_id": record["scene_id"], "frame_id": record["frame_id"]}
        proposal_count = None
        failure_reason = "technical_runtime_failure"
        try:
            with Image.open(resolve(record["rgb"])) as image:
                rgb = np.asarray(image.convert("RGB"))
            pose = read_matrix(resolve(record["pose"]))
            if args.cached:
                with np.load(resolve(record["teacher_npz"]), allow_pickle=False) as saved:
                    masks = saved["masks"]
                    proposal_count = len(masks)
                    attempts += proposal_count
                    points = saved["points"]
                    valid = saved["valid"] if "valid" in saved else None
            else:
                proposals = generator.generate(rgb)
                masks = np.stack([proposal["segmentation"] for proposal in proposals]) if proposals else np.zeros((0, *rgb.shape[:2]), bool)
                proposal_count = len(masks)
                attempts += proposal_count
                tensor = torch.as_tensor(rgb.copy(), device=args.device).permute(2, 0, 1).float() / 255
                with torch.inference_mode():
                    geometry = moge.infer(tensor, resolution_level=settings["resolution_level"],
                                          force_projection=True, apply_mask=True,
                                          use_fp16=settings["fp16"] and args.device != "cpu")
                points = geometry["points"].cpu().numpy()
                valid = geometry["mask"].cpu().numpy() if "mask" in geometry else None
            failure_reason = "coordinate_lifting_validation"
            lifted = lift_masks(rgb, points, masks, valid, pose, record.get("bounds"))
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            # A frame teacher failure has no known proposal denominator unless
            # SAM completed. Never manufacture an attempt or historic count.
            frame_failures += 1
            log(stage="frame_teacher", **identity, status="failed", reason=str(error))
            for object_id in range(proposal_count or 0):
                log(stage="export", **identity, object_id=object_id, status="rejected", reason=failure_reason)
            continue
        accepted = []
        for object_id, mask in enumerate(lifted["masks"]):
            reason = proposal_support(mask, lifted["points"], cfg["data"]["voxel_size"], settings["min_voxels"],
                                      masks[object_id], settings["max_frame_fraction"], settings["reject_border"],
                                      settings["reject_disconnected"], settings["connectivity"])
            if reason is None:
                accepted.append(object_id)
            log(stage="export", **identity, object_id=object_id, status="exported" if reason is None else "rejected", reason=reason)
        if accepted:
            filename = f"samples/frame_{serial:08d}.npz"
            np.savez_compressed(output / filename, points=lifted["points"], colors=lifted["colors"],
                                masks=lifted["masks"][accepted], object_ids=np.asarray(accepted), pixel_ids=lifted["pixel_ids"])
            with manifest.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({**identity, "sample": filename, "object_ids": accepted}) + "\n")
            exported += len(accepted)
    report = {"selected_frames": len(selected), "attempts": attempts, "exported": exported,
              "frame_failures": frame_failures, "historical_counts_reproduced": False,
              "reference_annotations_read": False, "config": cfg}
    (output / "export_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "config"}, indent=2))


if __name__ == "__main__":
    main()
