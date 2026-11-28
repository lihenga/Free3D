import hashlib
import json
import os
from pathlib import Path
import random
import subprocess

import numpy as np
import torch
import yaml

from free3d.model import Free3DModel


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def build_model(config):
    return Free3DModel(**config["model"], voxel_size=config["data"]["voxel_size"],
                       max_scene_size=config["data"]["max_scene_size"])


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance(config):
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                           cwd=Path(__file__).resolve().parents[1]).decode().strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"],
                                             cwd=Path(__file__).resolve().parents[1]).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "unknown", None
    return {"config": config, "code_revision": revision, "dirty_worktree": dirty,
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "hip": torch.version.hip,
            "manifests": {key: {"path": value, "sha256": file_sha256(value)}
                          for key, value in config["data"].items() if key.endswith("manifest") and value and Path(value).is_file()}}


def atomic_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    path.with_suffix(path.suffix + ".sha256").write_text(file_sha256(path) + "\n", encoding="ascii")


def load_checkpoint(model, path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    state = payload["model"] if "model" in payload else payload
    model.load_state_dict(state, strict=True)
    return payload
