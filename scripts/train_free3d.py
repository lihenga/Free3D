"""Single-device or torchrun training; one scene and four queries per device."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from free3d.data import Free3DDataset
from free3d.evaluation import evaluate
from free3d.runtime import (atomic_checkpoint, build_model, load_config, provenance,
                           seed_everything, to_device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--work-dir", "--exp_dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--ir", type=int, choices=[0, 1])
    parser.add_argument("--fac", type=int, choices=[0, 1])
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["general"]["seed"] = args.seed
    for name in ("ir", "fac"):
        if getattr(args, name) is not None:
            cfg["model"][name] = bool(getattr(args, name))
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    local_rank, rank = int(os.environ.get("LOCAL_RANK", "0")), int(os.environ.get("RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    # All ranks construct the same initial model; data RNGs diverge afterwards.
    seed_everything(cfg["general"]["seed"])
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), **cfg["optimizer"])
    epochs = cfg["general"]["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: max(0, 1 - step / epochs) ** cfg["lr_scheduler"]["power"])
    amp = cfg["general"]["fp16"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=amp)
    start = 1
    resume = None
    if args.resume:
        resume = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        start = resume["epoch"] + 1
    if distributed:
        if device.type == "cuda":
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None)
    seed_everything(cfg["general"]["seed"] + rank)
    if resume and "rng_states" in resume:
        rng = resume["rng_states"][rank]
        torch.set_rng_state(rng["cpu"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"].cpu(), device)
    data = cfg["data"]
    dataset = Free3DDataset(data["train_manifest"], data["voxel_size"], data["max_scene_size"],
                            data["num_query"], is_training=True)
    validation = None
    if data.get("val_manifest"):
        validation = Free3DDataset(data["val_manifest"], data["voxel_size"], data["max_scene_size"])
        source_scenes = {record["scene_id"] for record in dataset.records}
        evaluation_scenes = {record["scene_id"] for record in validation.records}
        if source_scenes & evaluation_scenes:
            raise ValueError("Training and validation scene manifests overlap")
    sampler = DistributedSampler(dataset, seed=cfg["general"]["seed"]) if distributed else None
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, shuffle=sampler is None,
                        num_workers=cfg["general"]["num_workers"], collate_fn=dataset.collate_fn,
                        pin_memory=device.type == "cuda")
    output = Path(args.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (output / "run.json").write_text(json.dumps(provenance(cfg), indent=2), encoding="utf-8")
    for epoch in range(start, epochs + 1):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        totals = torch.zeros(3, device=device, dtype=torch.float64)
        for batch in loader:
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            context = torch.autocast(device_type="cuda", dtype=torch.float16) if amp else nullcontext()
            with context:
                loss, metrics = model(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            q = metrics["num_queries"]
            totals += totals.new_tensor([loss.item() * q, metrics[f"avg_point_iou_{cfg['model']['num_clicks']}"] * q, q])
        scheduler.step()
        if distributed:
            dist.all_reduce(totals)
        row = {"epoch": epoch, "loss": (totals[0] / totals[2]).item(),
               "train_iou_last": (totals[1] / totals[2]).item(), "lr": optimizer.param_groups[0]["lr"]}
        save = epoch % cfg["general"]["val_interval"] == 0 or epoch == epochs
        if save:
            # Each rank's Torch RNG controls augmentation, query sampling and
            # DataLoader worker seeds. Restore it when resuming at epoch bounds.
            rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
            states = [None] * dist.get_world_size() if distributed else [rng]
            if distributed:
                dist.all_gather_object(states, rng)
            if rank == 0:
                bare = model.module if distributed else model
                if validation is not None:
                    validation_rows = evaluate(bare, validation, device, data["num_query"])
                    row["val_iou"] = torch.tensor([item["iou"] for item in validation_rows]).mean(0).tolist()
                name = "epoch_1024_final.pth" if epoch == epochs == 1024 else f"epoch_{epoch:04d}.pth"
                atomic_checkpoint(output / name, {"model": bare.state_dict(), "optimizer": optimizer.state_dict(),
                                                  "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                                                  "epoch": epoch, "config": cfg, "rng_states": states})
        if rank == 0:
            print(json.dumps(row), flush=True)
            with (output / "train.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
