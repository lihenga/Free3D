"""Error-driven clicks, preserving the supplied Easy3D FP-before-FN tie rule."""

import torch


def _nearest_distance(points, others, chunk_size):
    distances = []
    for start in range(0, len(points), chunk_size):
        p = points[start:start + chunk_size]
        nearest = p.new_full((len(p),), float("inf"))
        for offset in range(0, len(others), chunk_size):
            d = torch.cdist(p.float(), others[offset:offset + chunk_size].float(),
                            compute_mode="donot_use_mm_for_euclid_dist")
            nearest = torch.minimum(nearest, d.min(1).values)
        distances.append(nearest)
    return torch.cat(distances)


@torch.no_grad()
def simulate_clicks(logits, target, valid, coords, policy="largest_error", chunk_size=2048,
                    generator=None):
    if policy not in ("largest_error", "boundary", "random"):
        raise ValueError(f"Unknown click policy {policy}")
    target = target.bool()
    prediction = logits > 0
    labels = torch.full((len(target), 1), 2, dtype=torch.long, device=coords.device)
    indices = torch.zeros_like(labels)
    for query in range(len(target)):
        fp = prediction[query] & ~target[query] & valid
        fn = ~prediction[query] & target[query] & valid
        if policy == "random":
            errors = torch.where(fp | fn)[0]
            if len(errors):
                chosen = errors[torch.randint(len(errors), (), generator=generator, device=coords.device)]
                indices[query, 0] = chosen
                labels[query, 0] = target[query, chosen].long()
            continue
        best, chosen = -float("inf"), None
        # The source helper compares FP and FN separately, not their merged
        # connected components. Strict > keeps FP first on equal distances.
        for error in (fp, fn):
            ids = torch.where(error)[0]
            others = torch.where(~error)[0]
            if not len(ids) or not len(others):
                continue
            distance = _nearest_distance(coords[ids], coords[others], chunk_size)
            score = distance if policy == "largest_error" else -distance
            value, position = score.max(0)
            if value.item() > best:
                best, chosen = value.item(), ids[position]
        if chosen is not None:
            indices[query, 0] = chosen
            labels[query, 0] = target[query, chosen].long()
    return indices, labels
