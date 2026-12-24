"""Synthetic functional checks; no dataset or model downloads required."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import yaml

from easy3d.utils.utils import get_interaction_clicks
from easy3d.model.decoder import TwoWayTransformer
from free3d.clicks import simulate_clicks
from free3d.data import Free3DDataset, voxelize
from free3d.evaluation import cluster_interval
from free3d.model import Free3DModel
from free3d.pseudo import lift_masks, proposal_support
from free3d.runtime import atomic_checkpoint, load_checkpoint
from free3d.sparse import SparseConv, SparseDown, SparseGrid, SparseUp


ROOT = Path(__file__).resolve().parents[1]


def example_batch():
    coords = torch.cartesian_prod(torch.arange(4), torch.arange(3), torch.arange(2)).float()
    points = coords * 0.051
    colors = torch.rand(len(points), 3)
    masks = torch.stack([coords[:, 0] < 2, coords[:, 1] == 1])
    return voxelize(points, colors, masks)


class ReproductionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(17)

    def test_sparse_convolution_values_and_gradients_against_dense(self):
        coords = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 2, 1], [2, 1, 2], [1, 1, 1]])
        for depthwise, kernel_size in [(True, 7), (False, 3)]:
            with self.subTest(depthwise=depthwise):
                operator = SparseConv(2, 2 if depthwise else 3, kernel_size, depthwise).double()
                x = torch.randn(len(coords), 2, dtype=torch.double, requires_grad=True)
                y = operator(x, SparseGrid(coords))
                reference_x = x.detach().clone().requires_grad_()
                reference_weight = operator.weight.detach().clone().requires_grad_()
                dense = x.new_zeros((1, 2, 3, 3, 3))
                dense[0, :, coords[:, 0], coords[:, 1], coords[:, 2]] = reference_x.T
                if depthwise:
                    weight = reference_weight.T.reshape(2, 1, kernel_size, kernel_size, kernel_size)
                else:
                    weight = reference_weight.permute(2, 1, 0).reshape(3, 2, kernel_size, kernel_size, kernel_size)
                dense_y = F.conv3d(dense, weight, padding=kernel_size // 2, groups=2 if depthwise else 1)
                reference_y = dense_y[0, :, coords[:, 0], coords[:, 1], coords[:, 2]].T
                torch.testing.assert_close(y, reference_y)
                (y.square().sum()).backward()
                (reference_y.square().sum()).backward()
                torch.testing.assert_close(x.grad, reference_x.grad)
                torch.testing.assert_close(operator.weight.grad, reference_weight.grad)

    def test_sparse_down_and_inverse_against_dense(self):
        coords = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 2, 1], [3, 1, 2], [1, 1, 1]])
        grid = SparseGrid(coords)
        x = torch.randn(len(coords), 2, dtype=torch.double, requires_grad=True)
        down = SparseDown(2, 3).double()
        y, coarse = down(x, grid)
        dense = x.new_zeros((1, 2, 4, 4, 4))
        dense[0, :, coords[:, 0], coords[:, 1], coords[:, 2]] = x.T
        weight = down.weight.permute(2, 1, 0).reshape(3, 2, 2, 2, 2)
        reference = F.conv3d(dense, weight, stride=2)
        c = coarse.coords
        torch.testing.assert_close(y, reference[0, :, c[:, 0], c[:, 1], c[:, 2]].T)
        up = SparseUp(3, 2).double()
        actual = up(y, grid)
        coarse_dense = x.new_zeros((1, 3, 2, 2, 2))
        coarse_dense[0, :, c[:, 0], c[:, 1], c[:, 2]] = y.T
        weight_up = up.weight.permute(1, 2, 0).reshape(3, 2, 2, 2, 2)
        expected = F.conv_transpose3d(coarse_dense, weight_up, stride=2)
        torch.testing.assert_close(actual, expected[0, :, coords[:, 0], coords[:, 1], coords[:, 2]].T)
        actual.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_clicks_match_supplied_helper_including_ties_and_invalid(self):
        for _ in range(5):
            batch = example_batch()
            target = batch["query_gt_voxel_mask"]
            logits = torch.randn(target.shape)
            expected = get_interaction_clicks(len(target), target.shape[1], logits, target,
                                               batch["voxel_valid"], batch["voxel_coords"], "cpu")
            actual = simulate_clicks(logits, target, batch["voxel_valid"], batch["voxel_coords"], chunk_size=3)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b.long())
            _, labels = simulate_clicks(torch.where(target, 10., -10.), target,
                                        batch["voxel_valid"], batch["voxel_coords"])
            self.assertTrue((labels == 2).all())

    def test_lifting_retains_background_and_uses_only_aligned_pixels(self):
        rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        points = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
        points[0, 1] = np.inf
        masks = np.zeros((1, 2, 3), bool)
        masks[0, 0] = True
        pose = np.eye(4)
        pose[:3, 3] = [10, 20, 30]
        lifted = lift_masks(rgb, points, masks, camera_to_scene=pose)
        self.assertEqual(len(lifted["points"]), 5)
        self.assertEqual(lifted["masks"].sum(), 2)
        np.testing.assert_allclose(lifted["points"][0], points[0, 0] + [10, 20, 30])
        self.assertEqual(lifted["masks"].shape[1], len(lifted["points"]))

    def test_ir_fac_ablation_forward_backward_and_user_inference(self):
        batch = example_batch()
        for ir, fac in [(True, True), (True, False), (False, True), (False, False)]:
            with self.subTest(ir=ir, fac=fac):
                model = Free3DModel(embedding_dim=16, mlp_dim=32, channels=[4, 8], block_reps=1,
                                    expansion=2, num_clicks=3, ir=ir, fac=fac)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
                loss, _, result = model(batch, return_predictions=True)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertGreater(model.encoder.stem.weight.grad.abs().sum().item(), 0)
                if fac:
                    self.assertGreater(model.fac_projection.weight.grad.abs().sum().item(), 0)
                if ir:
                    self.assertGreater(model.encoder.encoder[0].blocks[0].depthwise.weight.grad.abs().sum().item(), 0)
                optimizer.step()
                self.assertEqual(result["point_iou"].shape, (2, 3))
                model.eval()
                with torch.no_grad():
                    encoded = model.encode(batch["voxel_coords"], batch["voxel_features"])
                    a = model.decode(encoded, torch.tensor([[0]]), torch.tensor([[1]]))
                    b = model.decode(encoded, torch.tensor([[0, 3]]), torch.tensor([[1, 2]]))
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
                    inferred = model.predict(encoded, batch["voxel_coords"][[0]][None], torch.tensor([[1]]))
                    torch.testing.assert_close(a, inferred)
                    containing = model.predict(encoded, batch["voxel_coords"][[0]][None] + .9, torch.tensor([[1]]))
                    torch.testing.assert_close(a, containing)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "model.pth"
                    atomic_checkpoint(path, {"model": model.state_dict()})
                    load_checkpoint(model, path)
                    self.assertTrue(path.with_suffix(".pth.sha256").exists())

    def test_default_architecture_ten_click_forward(self):
        model = Free3DModel().eval()
        loss, _, result = model(example_batch(), return_predictions=True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(result["point_iou"].shape, (2, 10))
        self.assertEqual(model.fac_projection.in_features, 544)
        self.assertTrue(torch.isfinite(model.encoder.encoder[-1].blocks[-1].depthwise.weight.grad).all())
        print("reconstructed_default_parameters=", sum(p.numel() for p in model.parameters()))

    def test_export_filters_are_reference_free_and_partition_reasons(self):
        points = np.array([[0, 0, 0], [.051, 0, 0], [1, 0, 0]], np.float32)
        mask = np.array([True, True, False])
        image_mask = np.zeros((5, 5), bool)
        image_mask[1:3, 1:3] = True
        self.assertIsNone(proposal_support(mask, points, mask_2d=image_mask))
        self.assertEqual(proposal_support(mask, points, min_voxels=3), "insufficient_voxel_support")
        image_mask[0, 0] = True
        self.assertEqual(proposal_support(mask, points, mask_2d=image_mask), "border_or_frame_coverage")
        self.assertEqual(proposal_support(np.array([True, False, True]), points), "fragmented_components")
        self.assertEqual(proposal_support(np.array([True, False, False]),
                                         np.array([[0, 0, 0], [.01, 0, 0], [1, 0, 0]], np.float32)),
                         "insufficient_voxel_support")
        self.assertEqual(proposal_support(np.array([False, True, True]),
                                         np.array([[0, 0, 0], [.01, 0, 0], [1, 0, 0]], np.float32)),
                         "insufficient_voxel_support")

    def test_shared_decoder_keeps_baseline_behavior_without_padding(self):
        decoder = TwoWayTransformer(16, 32).eval()
        scene, pe, clicks = torch.randn(2, 5, 16), torch.randn(2, 5, 16), torch.randn(2, 4, 16)
        with torch.no_grad():
            original = decoder(scene, pe, clicks)
            masked = decoder(scene, pe, clicks, clicks_padding_mask=torch.zeros(2, 4, dtype=torch.bool))
        for actual, expected in zip(masked, original):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_cluster_bootstrap_preserves_object_macro_weighting(self):
        interval = cluster_interval(np.array([[0.2, 0.5]] * 3), ["a", "b", "b"], resamples=100)
        np.testing.assert_allclose(interval, [[0.2, 0.5], [0.2, 0.5]])

    def test_cached_export_numeric_order_filter_before_stride_and_cli_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = yaml.safe_load((ROOT / "configs/free3d.yaml").read_text())
            config["teacher"].update(frame_stride=2, reject_border=False)
            config["general"].update(epochs=1, val_interval=1, num_workers=0, fp16=False)
            config["model"].update(channels=[4, 8], embedding_dim=16, mlp_dim=32, block_reps=1,
                                    expansion=2, num_clicks=2)
            config["data"]["val_manifest"] = None
            rgb = np.full((4, 4, 3), 128, np.uint8)
            points = np.stack(np.meshgrid(np.arange(4) * .06, np.arange(4) * .06, [1], indexing="ij"), -1).reshape(4, 4, 3).astype(np.float32)
            masks = np.zeros((1, 4, 4), bool)
            masks[0, :2] = True
            Image.fromarray(rgb).save(root / "rgb.png")
            np.savetxt(root / "pose.txt", np.eye(4))
            np.savetxt(root / "intrinsics.txt", np.eye(3))
            np.savez(root / "teacher.npz", points=points, masks=masks)
            frames = []
            for frame in [100, 2, 1, 10]:
                frames.append({"scene_id": "synthetic", "frame_id": frame, "rgb": "missing.png" if frame == 2 else "rgb.png",
                               "pose": "pose.txt", "intrinsics": "intrinsics.txt", "teacher_npz": "teacher.npz"})
            (root / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in frames))
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config))
            subprocess.run([sys.executable, str(ROOT / "scripts/build_pseudo.py"), str(config_path),
                            "--frames", str(root / "frames.jsonl"), "--output", str(root / "export"), "--cached", "--device", "cpu"], check=True)
            sampled = [json.loads(line) for line in (root / "export/sampled_frames.jsonl").read_text().splitlines()]
            self.assertEqual([row["frame_id"] for row in sampled], [1, 100])
            manifest = root / "export/train.jsonl"
            dataset = Free3DDataset(manifest)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset[0]["query_gt_point_mask"].shape, (1, 16))
            config["data"]["train_manifest"] = str(manifest)
            config_path.write_text(yaml.safe_dump(config))
            subprocess.run([sys.executable, str(ROOT / "scripts/train_free3d.py"), str(config_path),
                            "--work-dir", str(root / "run"), "--device", "cpu"], check=True)
            checkpoint = root / "run/epoch_0001.pth"
            self.assertTrue(checkpoint.is_file())
            subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_free3d.py"), str(config_path),
                            "--checkpoint", str(checkpoint), "--manifest", str(manifest),
                            "--output", str(root / "metrics.jsonl"), "--device", "cpu", "--bootstrap", "100"], check=True)
            rows = (root / "metrics.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 2)
            (root / "clicks.json").write_text(json.dumps({"coords": [[[0, 0, 1]]], "labels": [[1]]}))
            np.savez(root / "input.npz", points=points.reshape(-1, 3), colors=rgb.reshape(-1, 3))
            subprocess.run([sys.executable, str(ROOT / "scripts/infer_free3d.py"), str(config_path),
                            "--checkpoint", str(checkpoint), "--input", str(root / "input.npz"),
                            "--clicks", str(root / "clicks.json"), "--output", str(root / "prediction.npz"),
                            "--device", "cpu"], check=True)
            with np.load(root / "prediction.npz") as predicted:
                self.assertEqual(predicted["masks"].shape, (1, 16))
            subprocess.run([sys.executable, str(ROOT / "scripts/summarize_free3d.py"), str(root / "metrics.jsonl"),
                            "--output", str(root / "summary.json")], check=True)
            self.assertEqual(json.loads((root / "summary.json").read_text())["seeds"], [17])


if __name__ == "__main__":
    unittest.main(verbosity=2)
