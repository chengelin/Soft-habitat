"""Soft-Habitat pooling for lesion classification using regional feature dispersion.

Standalone 2D implementation of the context-weighted readout and its Mass variant.
The study backbone stays frozen. Call update_bank once after each optimizer step.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import torchvision.models as tv

__all__ = ["SoftHabitatClassifier", "SoftHabitatReadout", "crop_lesion_roi"]

PRETRAINED = {
    "convnextv2_tiny": {
        "url": "https://dl.fbaipublicfiles.com/convnext/convnextv2/im1k/convnextv2_tiny_1k_224_ema.pt",
        "filename": "convnextv2_tiny_1k_224_ema.pt",
        "sha256": "b23c89e2e601d2459bc35f8fef1bf6a3e9c90ab44b2f5b2d1117b984ac7f89a4",
    },
    "swin_v2_t": {
        "url": "https://download.pytorch.org/models/swin_v2_t-b137f0e2.pth",
        "filename": "swin_v2_t-b137f0e2.pth",
        "sha256": "b137f0e2d744bbe1e82ad10ddb8dc938676cf04a4332eae66e45c2048ac09711",
    },
}


class _PrototypeBank(nn.Module):
    """Shared foreground prototypes stored as buffers, outside the optimizer."""

    def __init__(self):
        super().__init__()
        self.num_prototypes, self.feature_dim = 4, 128
        self.temperature, self.momentum = 0.1, 0.99
        self.collapse_threshold = 0.9
        self.prior_momentum, self.min_prior = 0.95, 0.02
        self.register_buffer("prototypes", F.normalize(torch.randn(4, 128), dim=1))
        # Kept for compatibility with the study state. Does not affect assignments.
        self.register_buffer("occupancy_prior", torch.full((4,), 0.25))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def initialize(self, tokens: torch.Tensor, iterations: int=8) -> None:
        """Farthest-first seeding followed by eight spherical refinement steps."""
        if not self.training:
            raise RuntimeError("Initialize prototypes from training descriptors only")
        if tokens.ndim != 2 or tokens.shape[1] != self.feature_dim:
            raise ValueError('tokens must have shape [N, feature_dim]')
        if tokens.shape[0] < self.num_prototypes:
            raise ValueError('not enough foreground tokens to initialize prototypes')
        tokens = F.normalize(tokens.detach(), dim=1)
        centers = [tokens[0]]
        min_distance = 1.0 - tokens @ centers[0]
        for _ in range(1, self.num_prototypes):
            next_index = torch.argmax(min_distance)
            centers.append(tokens[next_index])
            distance = 1.0 - tokens @ centers[-1]
            min_distance = torch.minimum(min_distance, distance)
        centers = torch.stack(centers)
        for _ in range(iterations):
            labels = torch.argmax(tokens @ centers.T, dim=1)
            updated = []
            for index in range(self.num_prototypes):
                members = tokens[labels == index]
                updated.append(members.mean(0) if len(members) else centers[index])
            centers = F.normalize(torch.stack(updated), dim=1)
        self.prototypes.copy_(centers)
        self.initialized.fill_(True)

    def assign(self, tokens):
        normalized = F.normalize(tokens, dim=1)
        prototypes = F.normalize(self.prototypes.detach().clone(), dim=1)
        similarity = normalized @ prototypes.T
        return ((similarity / self.temperature).softmax(1), similarity)

    @torch.no_grad()
    def update(self, tokens: torch.Tensor, assignments: torch.Tensor) -> None:
        if not self.training:
            raise RuntimeError("Prototype updates require training mode")
        normalized_tokens = F.normalize(tokens.detach(), dim=1)
        weights = assignments.detach()
        mass = weights.sum(dim=0)
        means = weights.T @ normalized_tokens
        means = means / mass[:, None].clamp_min(1e-06)
        valid = mass > 0.0001
        updated = self.prototypes.clone()
        updated[valid] = self.momentum * self.prototypes[valid] + (1.0 - self.momentum) * means[valid]
        updated = F.normalize(updated, dim=1)
        for _ in range(self.num_prototypes):
            pairwise = updated @ updated.T
            pairwise.fill_diagonal_(-1.0)
            flat_index = pairwise.argmax()
            first = flat_index // self.num_prototypes
            second = flat_index % self.num_prototypes
            if pairwise[first, second] <= self.collapse_threshold:
                break
            replace = first if mass[first] < mass[second] else second
            keep = torch.arange(self.num_prototypes, device=updated.device) != replace
            nearest = (normalized_tokens @ updated[keep].T).max(dim=1).values
            updated[replace] = normalized_tokens[nearest.argmin()]
        self.prototypes.copy_(F.normalize(updated, dim=1))
        empirical_prior = mass / mass.sum().clamp_min(1e-06)
        prior = self.prior_momentum * self.occupancy_prior + (1.0 - self.prior_momentum) * empirical_prior
        prior = prior.clamp_min(self.min_prior)
        self.occupancy_prior.copy_(prior / prior.sum())

    def forward(self, descriptors, mask):
        valid = mask[:, 0] > 0.5
        tokens = descriptors.movedim(1, -1)[valid]
        if not bool(self.initialized):
            if not self.training:
                raise RuntimeError("Load a fitted model before evaluation")
            self.initialize(tokens)
        weights, _ = self.assign(tokens)
        dense = descriptors.new_zeros((*valid.shape, self.num_prototypes))
        dense[valid] = weights
        return dense.movedim(-1, 1)


def _resize_mask(mask, shape):
    return F.adaptive_max_pool2d(mask.float(), shape)


def crop_lesion_roi(image, mask, size=128, context=1.25):
    """Center a square crop on each foreground box. Keep the mask binary."""
    if image.ndim != 4 or image.shape[1] != 1 or mask.shape != image.shape:
        raise ValueError("Expected matching image and mask with shape [B, 1, H, W]")
    batch, _, height, width = image.shape
    transforms = []
    for sample in mask:
        points = (sample[0] > 0.5).nonzero()
        if not len(points):
            raise ValueError("A nonempty lesion mask is required for every image")
        low, high = points.amin(0).float(), points.amax(0).float() + 1
        center = (low + high) / 2
        side = ((high - low).max() * context).clamp_min(8)
        zero = side.new_zeros(())
        x = torch.stack((side / width, zero, 2 * center[1] / width - 1))
        y = torch.stack((zero, side / height, 2 * center[0] / height - 1))
        transforms.append(torch.stack((x, y)))
    grid = F.affine_grid(torch.stack(transforms), (batch, 1, size, size), align_corners=False)
    roi = F.grid_sample(image.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    support = F.grid_sample(mask.float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)
    if (support.flatten(1).sum(1) == 0).any():
        raise ValueError("ROI sampling erased a lesion")
    return roi, support


def _moments(features, assignments):
    """Weighted channel means and centered population SDs, shape [B, K, C]."""
    f, a = features.float().flatten(2), assignments.float().flatten(2)
    mass = a.sum(-1).clamp_min(1e-6).unsqueeze(-1)
    mean = torch.einsum("bkn,bcn->bkc", a, f) / mass
    centered = f[:, None] - mean.unsqueeze(-1)
    var = (a[:, :, None] * centered.square()).sum(-1) / mass
    return mean, (var + 1e-6).sqrt() - 0.001


def _load_pretrained(name, weights_path=None):
    spec = PRETRAINED[name]
    path = Path(weights_path) if weights_path is not None else Path(torch.hub.get_dir()) / "checkpoints" / spec["filename"]
    if not path.is_file():
        if weights_path is not None:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(spec["url"], str(path), hash_prefix=spec["sha256"])
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != spec["sha256"]:
        raise RuntimeError("Official pretrained weight SHA-256 mismatch: " + name)
    return torch.load(path, map_location="cpu", weights_only=True)


class _BackboneAdapter(nn.Module):
    def __init__(self, name, pretrained, weights_path):
        super().__init__()
        if name not in PRETRAINED:
            raise ValueError("Choose convnextv2_tiny or swin_v2_t")
        self.name = name
        state = _load_pretrained(name, weights_path) if pretrained or weights_path is not None else None
        # Temporary task heads preserve the study's random initialization order.
        if name == "convnextv2_tiny":
            import timm
            from timm.models.convnext import checkpoint_filter_fn
            net = timm.create_model(name, pretrained=False, num_classes=1000)
            if state is not None:
                net.load_state_dict(checkpoint_filter_fn(state, net), strict=True)
            net.reset_classifier(2)
            net.reset_classifier(0)
        else:
            net = tv.swin_v2_t(weights=None)
            if state is not None:
                net.load_state_dict(state, strict=True)
            net.head = nn.Linear(net.head.in_features, 2)
            net.head = nn.Identity()
        self.net = net
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def normalize(self, x):
        rgb = ((x.float() + 1) / 2).clamp(0, 1).repeat(1, 3, 1, 1)
        return (rgb - self.mean) / self.std

    def early(self, x):
        x = self.normalize(x)
        if self.name == "convnextv2_tiny":
            stem = self.net.stem(x)
            return stem, self.net.stages[0](stem)
        stem = self.net.features[0](x)
        stage = self.net.features[1](stem)
        return stem.permute(0, 3, 1, 2), stage.permute(0, 3, 1, 2)

    def deep(self, x):
        x = self.normalize(x)
        if self.name == "convnextv2_tiny":
            return self.net.forward_features(x)
        return self.net.norm(self.net.features(x)).permute(0, 3, 1, 2)


class _Dispersion(nn.Module):
    """Four 16-dimensional heads. Both weighting rules use the mass center."""

    def __init__(self, weighting):
        super().__init__()
        if weighting not in {"context", "mass"}:
            raise ValueError("weighting must be 'context' or 'mass'")
        self.weighting = weighting
        self.query_norm = nn.LayerNorm(64)
        self.key_norm = nn.LayerNorm(256)
        self.query = nn.Linear(64, 64, bias=False)
        self.key = nn.Linear(256, 64, bias=False)
        self.value = nn.Linear(256, 64, bias=False)
        self.output = nn.Linear(64, 64, bias=False)
        self.score_strength = nn.Parameter(torch.zeros(4))
        nn.init.zeros_(self.output.weight)
        if weighting == "mass":
            # The original Mass arm keeps these parameters for state compatibility.
            for layer in (self.query, self.key, self.query_norm, self.key_norm):
                layer.requires_grad_(False)
            self.score_strength.requires_grad_(False)

    def forward(self, mean, std, mass, whole_mean, whole_std, context):
        valid = mass > 1e-6
        if not valid.any(1).all():
            raise ValueError("No valid region for one or more samples")
        used = mass * valid
        pi = used / used.sum(1, keepdim=True)
        batch, regions, _ = mean.shape

        scale = whole_std[:, None].clamp_min(0.1)
        offsets = torch.cat(((mean - whole_mean[:, None]) / scale,
                             (std - whole_std[:, None]) / scale), dim=-1).clamp(-5, 5)
        if self.weighting == "mass":
            alpha = pi[:, None, :].expand(-1, 4, -1)
        else:
            query = self.query(self.query_norm(context)).view(batch, 4, 16)
            keys = self.key(self.key_norm(offsets)).view(batch, regions, 4, 16).transpose(1, 2)
            query = F.normalize(query, dim=-1, eps=1e-6)
            keys = F.normalize(keys, dim=-1, eps=1e-6)
            scores = (query[:, :, None, :] * keys).sum(-1)
            scores = scores * (1 + self.score_strength.tanh())[None, :, None]
            scores = scores + pi.clamp_min(1e-30).log()[:, None, :]
            alpha = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)

        values = self.value(offsets).view(batch, regions, 4, 16).transpose(1, 2)
        center = (values * pi[:, None, :, None]).sum(2, keepdim=True)
        energy = (alpha[..., None] * (values - center).square()).sum(2).flatten(1)
        rms = (energy + 1e-4).sqrt() - 0.01
        normalized = rms / (rms.square().mean(1, keepdim=True) + 0.05**2).sqrt()
        return self.output(normalized), alpha, pi


class SoftHabitatReadout(nn.Module):
    """Plug-in local head for paired ROI feature maps and a 64-D global context.

    Pass ((stem, stage1), roi_mask, context) to forward. The two feature maps
    must share a spatial grid and channel count. Only the full classifier
    generates the 128-pixel crop and the global context automatically.
    """

    def __init__(self, channels=96, *, weighting="context", seed=42):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(channels, 128, 1, bias=False), nn.GroupNorm(8, 128), nn.GELU()
        )
        # Reserve the same two random draws as the historical constructor.
        # Neither temporary matrix is registered, trained or used in forward.
        nn.Linear(1024, 64)
        nn.Linear(64, 2)
        self.bank = _PrototypeBank()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 22000)
            self.roi_embed = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 64), nn.GELU())
            self.head = nn.Sequential(
                nn.LayerNorm(192), nn.Linear(192, 64), nn.GELU(), nn.Linear(64, 2)
            )
            torch.random.default_generator.manual_seed(seed + 22001)
            self.contrast = _Dispersion(weighting)

    def forward(self, pair, mask, global_context):
        stem, stage1 = pair
        if stem.ndim != 4 or stem.shape != stage1.shape:
            raise ValueError("Expected two aligned feature maps [B, C, H, W]")
        if mask.ndim != 4 or mask.shape[:2] != (len(stem), 1):
            raise ValueError("Expected a single-channel ROI mask per example")
        if global_context.shape != (len(stem), 64):
            raise ValueError("Expected context with shape [B, 64]")
        with torch.autocast(stem.device.type, enabled=False):
            context = global_context.float()
            values = self.projection(stage1.float())
            keys = self.projection(stem.float())
            support = (_resize_mask(mask, values.shape[2:]) > 0.5).float()
            if not (support.flatten(1).sum(1) > 0).all():
                raise ValueError("Each ROI must contain a lesion")
            numerator = F.avg_pool2d(keys * support, 3, stride=1, padding=1)
            denominator = F.avg_pool2d(support, 3, stride=1, padding=1)
            descriptors = numerator / denominator.clamp_min(1e-6)

            whole_mu, whole_sd = _moments(torch.cat((descriptors, values), dim=1), support)
            whole = torch.cat((whole_mu[:, 0], whole_sd[:, 0]), dim=1)
            roi_context = self.roi_embed(whole)
            memberships = self.bank(descriptors, support)
            mean, std = _moments(values, memberships)
            dispersion, attention, prior = self.contrast(
                mean, std, memberships.flatten(2).sum(2),
                whole_mu[:, 0, 128:], whole_sd[:, 0, 128:], context,
            )
            vector = torch.cat((roi_context, context, dispersion), dim=1)
            return {
                "local_logits": self.head(vector), "readout_vector": vector,
                "regional_contrast": dispersion, "assignments": memberships,
                "mask_small": support, "descriptors": descriptors,
                "region_mean": mean, "region_std": std,
                "attention_weights": attention, "mass_prior": prior,
                "roi_context": roi_context, "global_context": context,
            }

    @torch.no_grad()
    def update_bank(self, outputs):
        """Detached EMA once per complete optimizer batch, after optimizer.step()."""
        if not self.training:
            raise RuntimeError("EMA is training-only")
        tokens, weights = [], []
        for out in outputs:
            d, s = out["descriptors"].detach(), out["mask_small"]
            valid = s[:, 0] > 0.5
            with torch.autocast(d.device.type, enabled=False):
                assignments = self.bank(d, s)
            tokens.append(d.movedim(1, -1)[valid])
            weights.append(assignments.movedim(1, -1)[valid])
        if not tokens:
            raise ValueError("Pass a nonempty iterable of training outputs")
        with torch.autocast(tokens[0].device.type, enabled=False):
            self.bank.update(torch.cat(tokens), torch.cat(weights))


class SoftHabitatClassifier(nn.Module):
    """2D binary classifier with a shared, frozen ImageNet encoder.

    Use pretrained=True or weights_path for a study encoder. The offline
    default constructs a random encoder for interface tests or full-state loading.
    """

    def __init__(self, backbone="convnextv2_tiny", pretrained=False, weights_path=None,
                 *, weighting="context", seed=42):
        super().__init__()
        self.name = backbone
        self.weighting = weighting
        self.has_pretrained_encoder = pretrained or weights_path is not None
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.adapter = _BackboneAdapter(backbone, pretrained, weights_path)
            self.adapter.requires_grad_(False).eval()
            self.global_head = nn.Sequential(
                nn.Linear(1536, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 2)
            )
            self.habitat = SoftHabitatReadout(96, weighting=weighting, seed=seed)

    def train(self, mode=True):
        super().train(mode)
        self.adapter.eval()
        return self

    def forward(self, image, mask):
        if image.ndim != 4 or image.shape[1] != 1 or image.shape != mask.shape or not len(image):
            raise ValueError("Expected matching [B, 1, H, W] images and masks")
        if image.device != mask.device:
            raise ValueError("Image and mask must be on the same device")
        if not torch.isfinite(image).all() or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("Expected finite images and binary masks")
        if not mask.flatten(1).any(1).all():
            raise ValueError("A nonempty lesion mask is required for every image")
        with torch.autocast(image.device.type, dtype=torch.bfloat16, enabled=image.is_cuda):
            deep = self.adapter.deep(image)
            roi, roi_mask = crop_lesion_roi(image, mask)
            pair = self.adapter.early(roi)
        with torch.autocast(image.device.type, enabled=False):
            deep = deep.float()
            support = _resize_mask(mask, deep.shape[2:])
            masked_mean = (deep * support).sum((2, 3)) / support.sum((2, 3)).clamp_min(1)
            pooled = torch.cat((deep.mean((2, 3)), masked_mean), dim=1)
            head = self.global_head
            context = head[2](head[1](head[0](pooled)))
            global_logits = head[3](context)
            out = self.habitat(pair, roi_mask, context)
            out["global_logits"] = global_logits
            out["logits"] = (global_logits + out["local_logits"]) / 2
            return out

    def update_bank(self, outputs):
        self.habitat.update_bank(outputs)

    def load_head_state_dict(self, state):
        """Load a study head-only checkpoint using the matching pretrained encoder."""
        if not self.has_pretrained_encoder:
            raise ValueError("Load the matching official encoder before a head-only checkpoint")
        expected = self.state_dict()
        if set(state) != {k for k in expected if not k.startswith("adapter.")}:
            raise ValueError("Incomplete or unexpected head checkpoint")
        self.load_state_dict({**expected, **state}, strict=True)
