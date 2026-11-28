"""Free3D IR + FAC with the retained Easy3D two-way transformer/fusion."""

import torch
from torch import nn
from torch.nn import functional as F

from easy3d.model.decoder import TwoWayTransformer
from easy3d.utils.utils import HarmonicEncoding
from free3d.clicks import simulate_clicks
from free3d.encoder import SparseEncoder


def mask_iou(logits, target, valid=None):
    prediction, target = logits >= 0, target.bool()
    if valid is not None:
        prediction, target = prediction & valid, target & valid
    intersection = (prediction & target).sum(-1)
    union = (prediction | target).sum(-1)
    return intersection.float() / union.clamp_min(1)


class Free3DModel(nn.Module):
    def __init__(self, embedding_dim=256, mlp_dim=1024, voxel_size=0.05,
                 max_scene_size=40.0, num_clicks=10, ir=True, fac=True,
                 channels=(32, 64, 128, 256, 512), block_reps=2, expansion=4,
                 layer_scale=1e-6, backend="torch", click_policy="largest_error"):
        super().__init__()
        if embedding_dim % 8 or num_clicks < 1 or voxel_size <= 0 or max_scene_size <= 0:
            raise ValueError("Invalid embedding dimension, click budget or spatial scale")
        self.encoder = SparseEncoder(channels, block_reps, ir, expansion, layer_scale, backend)
        self.F, self.C, self.fac = embedding_dim, num_clicks, fac
        self.voxel_size, self.max_scene_size = voxel_size, max_scene_size
        self.click_policy = click_policy
        self.encoder_projection = nn.Linear(channels[0], embedding_dim)
        self.pe = HarmonicEncoding(0, 12)
        self.position_proj = nn.Linear(72, embedding_dim)
        self.interaction_embeddings = nn.Embedding(3, embedding_dim)
        self.output_mask_tokens = nn.Embedding(2, embedding_dim)
        self.fac_projection = nn.Linear(2 * embedding_dim + channels[0], embedding_dim) if fac else None
        self.decoder = TwoWayTransformer(embedding_dim, mlp_dim)

    def encode(self, voxel_coords, voxel_features):
        if voxel_coords.ndim != 2 or voxel_coords.shape[1] != 3 or len(voxel_coords) == 0:
            raise ValueError("Expected nonempty [V,3] occupied voxel coordinates")
        if not torch.isfinite(voxel_coords).all() or (voxel_coords < 0).any():
            raise ValueError("Voxel coordinates must be finite and nonnegative")
        if not torch.equal(voxel_coords, voxel_coords.long().to(voxel_coords.dtype)):
            raise ValueError("Voxel coordinates must be integers")
        if len(torch.unique(voxel_coords, dim=0)) != len(voxel_coords):
            raise ValueError("Occupied voxel coordinates must be unique")
        if voxel_features.shape != (len(voxel_coords), 6) or not torch.isfinite(voxel_features).all():
            raise ValueError("Expected finite [V,6] XYZ+RGB voxel features")
        shallow = self.encoder(voxel_coords, voxel_features)
        return {"coords": voxel_coords.float(), "shallow": shallow,
                "embedding": self.encoder_projection(shallow)}

    def decode(self, encoded, click_voxel_ids, click_labels):
        """Predict masks from user clicks only. Labels: 1 positive, 0 negative, 2 invalid."""
        coords = encoded["coords"]
        if click_voxel_ids.ndim != 2 or click_voxel_ids.shape != click_labels.shape or click_labels.shape[1] == 0:
            raise ValueError("Clicks and polarities must have matching nonempty [Q,C] shape")
        if ((click_labels < 0) | (click_labels > 2)).any():
            raise ValueError("Click polarity must be 0, 1 or 2")
        valid = click_labels != 2
        if (((click_voxel_ids < 0) | (click_voxel_ids >= len(coords))) & valid).any():
            raise ValueError("Click voxel index is outside the occupied grid")
        ids = click_voxel_ids.long().clamp(0, len(coords) - 1)
        labels = click_labels.long()
        queries = len(ids)
        first = valid.long().argmax(1)
        anchor = coords[ids[torch.arange(queries, device=coords.device), first]]
        normalized = (coords[None] - anchor[:, None]) / (self.max_scene_size / self.voxel_size)
        voxel_pe = self.position_proj(self.pe(normalized))
        gather = ids[..., None].expand(-1, -1, self.F)
        click_pe = voxel_pe.gather(1, gather) * valid[..., None]
        type_embedding = self.interaction_embeddings(labels)
        if self.fac:
            feature = encoded["shallow"][ids] * valid[..., None]
            tokens = self.fac_projection(torch.cat([click_pe, type_embedding, feature], -1))
        else:
            tokens = click_pe + type_embedding
        output_tokens = self.output_mask_tokens.weight[None].expand(queries, -1, -1)
        tokens = torch.cat([output_tokens, tokens], 1)
        padding = torch.cat([torch.zeros((queries, 2), dtype=torch.bool, device=coords.device), ~valid], 1)
        scene, prompts = self.decoder(encoded["embedding"][None].expand(queries, -1, -1),
                                      voxel_pe, tokens, clicks_padding_mask=padding)
        masks = torch.einsum("qcf,qvf->qcv", prompts[:, :2], scene)
        return masks[:, 0] - masks[:, 1]

    def predict(self, encoded, click_coords, click_labels):
        """Use the containing voxel, then nearest occupied voxel if it is empty."""
        if click_coords.shape != (*click_labels.shape, 3) or not torch.isfinite(click_coords).all():
            raise ValueError("Expected finite voxel-space click coordinates [Q,C,3]")
        with torch.no_grad():
            distances = torch.cdist(click_coords.floor().reshape(-1, 3).float(), encoded["coords"])
            ids = distances.argmin(-1).reshape(click_labels.shape)
        return self.decode(encoded, ids, click_labels)

    def forward(self, batch, return_predictions=False):
        target = batch["query_gt_voxel_mask"].bool()
        valid = batch["voxel_valid"].bool()
        if target.ndim != 2 or len(target) == 0 or target.shape[1] != len(valid) or not valid.any():
            raise ValueError("Training requires nonempty queries and valid voxel support")
        encoded = self.encode(batch["voxel_coords"], batch["voxel_features"])
        prediction = encoded["embedding"].new_full(target.shape, -1)
        click_ids, click_labels = [], []
        total_loss = prediction.new_zeros(())
        log, point_curves, voxel_curves = {"num_queries": len(target)}, [], []
        gt = target[:, valid].float()
        for click in range(1, self.C + 1):
            ids, labels = simulate_clicks(prediction.detach(), target, valid,
                                         encoded["coords"], self.click_policy)
            click_ids.append(ids)
            click_labels.append(labels)
            proposed = self.decode(encoded, torch.cat(click_ids, 1), torch.cat(click_labels, 1))
            # A no-error click cannot change an already completed query.
            prediction = torch.where((labels != 2), proposed, prediction)
            logits = prediction[:, valid].float()
            bce = F.binary_cross_entropy_with_logits(logits, gt)
            probability = logits.sigmoid()
            dice = (1 - (2 * (probability * gt).sum(-1) + 1) /
                    (probability.sum(-1) + gt.sum(-1) + 1)).mean()
            total_loss = total_loss + (bce + dice) / self.C
            with torch.no_grad():
                voxel_iou = mask_iou(prediction, target, valid)
                point_logits = prediction[:, batch["point_voxel_id"]]
                point_iou = mask_iou(point_logits, batch["query_gt_point_mask"], batch["point_valid"])
                point_curves.append(point_iou)
                voxel_curves.append(voxel_iou)
                log.update({f"avg_voxel_iou_{click}": voxel_iou.mean().item(),
                            f"avg_point_iou_{click}": point_iou.mean().item(),
                            f"mask_bce_{click}": bce.item(), f"mask_dice_{click}": dice.item(),
                            f"valid_click_{click}": (labels != 2).float().mean().item()})
        if return_predictions:
            return total_loss, log, {"point_iou": torch.stack(point_curves, 1),
                                     "voxel_iou": torch.stack(voxel_curves, 1),
                                     "point_logits": point_logits, "voxel_logits": prediction,
                                     "click_ids": torch.cat(click_ids, 1),
                                     "click_labels": torch.cat(click_labels, 1)}
        return total_loss, log
