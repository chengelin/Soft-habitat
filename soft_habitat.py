"""Model-only soft-habitat implementation for 2D binary classification.

The final C-path is preserved; training runners, comparison methods and figures
are intentionally outside this module. Existing classifier state_dict keys are
retained. Historical sinkhorn_epsilon denotes the cosine-softmax temperature;
the final bank does not perform Sinkhorn balancing.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
import torchvision.models as tv

PRETRAINED = {'resnet34': {'url': 'https://download.pytorch.org/models/resnet34-b627a593.pth',
              'family': 'ImageNet1K',
              'filename': 'resnet34-b627a593.pth',
              'sha256': 'b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f',
              'bytes': 87319819},
 'convnextv2_tiny': {'url': 'https://dl.fbaipublicfiles.com/convnext/convnextv2/im1k/convnextv2_tiny_1k_224_ema.pt',
                     'family': 'ImageNet1K_FCMAE',
                     'filename': 'convnextv2_tiny_1k_224_ema.pt',
                     'sha256': 'b23c89e2e601d2459bc35f8fef1bf6a3e9c90ab44b2f5b2d1117b984ac7f89a4',
                     'bytes': 114604243},
 'swin_v2_t': {'url': 'https://download.pytorch.org/models/swin_v2_t-b137f0e2.pth',
               'family': 'ImageNet1K',
               'filename': 'swin_v2_t-b137f0e2.pth',
               'sha256': 'b137f0e2d744bbe1e82ad10ddb8dc938676cf04a4332eae66e45c2048ac09711',
               'bytes': 113902449}}

class IndependentPrototypeBank(nn.Module):
    """Foreground cosine-softmax assignment and training-only EMA state."""

    def __init__(self, num_prototypes: int, feature_dim: int, momentum: float=0.99, sinkhorn_epsilon: float=0.07, sinkhorn_iterations: int=3, balance_strength: float=0.25, prior_momentum: float=0.95, min_prior: float=0.02, collapse_threshold: float=0.9) -> None:
        super().__init__()
        if num_prototypes < 2:
            raise ValueError('num_prototypes must be at least 2')
        if not 0.0 <= balance_strength <= 1.0:
            raise ValueError('balance_strength must be in [0, 1]')
        self.num_prototypes = num_prototypes
        self.feature_dim = feature_dim
        self.momentum = momentum
        self.sinkhorn_epsilon = sinkhorn_epsilon
        self.sinkhorn_iterations = sinkhorn_iterations
        self.balance_strength = balance_strength
        self.prior_momentum = prior_momentum
        self.min_prior = min_prior
        self.collapse_threshold = collapse_threshold
        prototypes = F.normalize(torch.randn(num_prototypes, feature_dim), dim=1)
        self.register_buffer('prototypes', prototypes)
        self.register_buffer('occupancy_prior', torch.full((num_prototypes,), 1.0 / num_prototypes))
        self.register_buffer('initialized', torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def initialize(self, tokens: torch.Tensor, iterations: int=8) -> None:
        """Initialize prototypes by k-means++ using training foreground tokens."""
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
        return ((similarity / self.sinkhorn_epsilon).softmax(1), similarity)

    @torch.no_grad()
    def update(self, tokens: torch.Tensor, assignments: torch.Tensor) -> None:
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

    def forward(self, feature_map: torch.Tensor, foreground_mask: torch.Tensor, update_prototypes: bool=False) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate dense soft habitats for a 2-D or 3-D feature map.

            Args:
                feature_map: ``[B, C, *spatial]`` deep features.
                foreground_mask: ``[B, 1, *spatial]`` lesion mask.
            Returns:
                assignments and similarities, both ``[B, K, *spatial]``.
            """
        if feature_map.ndim not in {4, 5} or foreground_mask.ndim != feature_map.ndim:
            raise ValueError('prototype bank expects matching 2-D or 3-D tensors')
        batch, channels, *spatial_shape = feature_map.shape
        if channels != self.feature_dim:
            raise ValueError(f'expected {self.feature_dim} feature channels, got {channels}')
        flat_features = feature_map.movedim(1, -1).reshape(-1, channels)
        flat_mask = foreground_mask.reshape(-1) > 0.5
        foreground_tokens = flat_features[flat_mask]
        if foreground_tokens.shape[0] == 0:
            raise ValueError('batch contains no foreground tokens')
        if foreground_tokens.shape[0] < self.num_prototypes and (not bool(self.initialized)):
            raise ValueError('uninitialized prototype bank has too few foreground tokens')
        if not bool(self.initialized):
            if not self.training:
                raise RuntimeError('prototype bank is not initialized for inference')
            self.initialize(foreground_tokens)
        token_assignments, token_similarities = self.assign(foreground_tokens)
        if update_prototypes:
            if not self.training:
                raise RuntimeError('prototypes may only be updated in training mode')
            self.update(foreground_tokens, token_assignments)
        token_count = batch
        for length in spatial_shape:
            token_count *= length
        dense_assignments = feature_map.new_zeros((token_count, self.num_prototypes))
        dense_similarities = feature_map.new_zeros((token_count, self.num_prototypes))
        dense_assignments[flat_mask] = token_assignments
        dense_similarities[flat_mask] = token_similarities
        dense_assignments = dense_assignments.view(batch, *spatial_shape, -1).movedim(-1, 1)
        dense_similarities = dense_similarities.view(batch, *spatial_shape, -1).movedim(-1, 1)
        return (dense_assignments, dense_similarities)

def _resize_mask(mask: torch.Tensor, spatial_shape: tuple[int, ...]) -> torch.Tensor:
    """Downsample masks without erasing small foreground regions."""
    if mask.ndim == 4:
        return F.adaptive_max_pool2d(mask.float(), spatial_shape)
    if mask.ndim == 5:
        return F.adaptive_max_pool3d(mask.float(), spatial_shape)
    raise ValueError("mask must be a 2-D or 3-D spatial tensor")

def crop_lesion_roi(image, mask, size=128, context=1.25):
    if image.ndim != 4 or mask.shape[1] != 1:
        raise ValueError("This development candidate supports 2D only")
    b, _, height, width = image.shape
    transforms = []
    for i in range(b):
        points = (mask[i, 0] > .5).nonzero()
        if not len(points):
            raise ValueError("Empty lesion mask")
        low, high = points.amin(0).float(), points.amax(0).float() + 1
        center = (low + high) / 2
        side = ((high-low).max() * context).clamp_min(8)
        zero = side.new_zeros(())
        transforms.append(torch.stack((torch.stack((side/width, zero, 2*center[1]/width-1)),
            torch.stack((zero, side/height, 2*center[0]/height-1)))))
    theta = torch.stack(transforms)
    grid = F.affine_grid(theta, (b, image.shape[1], size, size), align_corners=False)
    roi = F.grid_sample(image.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    roi_mask = F.grid_sample(mask.float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)
    if (roi_mask.flatten(1).sum(1) == 0).any():
        raise ValueError("ROI sampling erased a lesion")
    return roi, roi_mask

def regional_moments(features,assignments):
    f,a=features.float().flatten(2),assignments.float().flatten(2)
    mass=a.sum(-1)
    mean=torch.einsum('bkn,bcn->bkc',a,f)/mass.clamp_min(1e-6).unsqueeze(-1)
    # Direct centered moments avoid catastrophic cancellation on constant maps.
    var=(a[:,:,None,:]*(f[:,None,:,:]-mean[:,:,:,None]).square()).sum(-1)/mass.clamp_min(1e-6).unsqueeze(-1)
    std=(var+1e-6).sqrt()-.001
    return mean,std

def assignment_features(features, support, arm):
    if arm == 'pointwise':
        return features
    numerator = F.avg_pool2d(features * support, 3, stride=1, padding=1)
    denominator = F.avg_pool2d(support, 3, stride=1, padding=1)
    return numerator / denominator.clamp_min(1e-6)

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
    """Shared early/deep encoder interface with historical initialization order."""
    def __init__(self, name, pretrained=False, weights_path=None):
        super().__init__()
        if name not in PRETRAINED:
            raise ValueError("Choose resnet34, convnextv2_tiny, or swin_v2_t")
        self.name = name
        weights = _load_pretrained(name, weights_path) if pretrained or weights_path is not None else None
        # The temporary 2-class head preserves the formal constructor's RNG order.
        if name == "resnet34":
            net = tv.resnet34(weights=None)
            if weights is not None: net.load_state_dict(weights, strict=True)
            net.fc = nn.Linear(512, 2)
            net.fc = nn.Identity()
        elif name == "convnextv2_tiny":
            import timm
            from timm.models.convnext import checkpoint_filter_fn
            net = timm.create_model("convnextv2_tiny", pretrained=False, num_classes=1000)
            if weights is not None: net.load_state_dict(checkpoint_filter_fn(weights, net), strict=True)
            net.reset_classifier(2)
            net.reset_classifier(0)
        else:
            net = tv.swin_v2_t(weights=None)
            if weights is not None: net.load_state_dict(weights, strict=True)
            net.head = nn.Linear(net.head.in_features, 2)
            net.head = nn.Identity()
        self.net = net
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.early_channels = 64 if name == "resnet34" else 96
        self.deep_channels = 512 if name == "resnet34" else 768

    def normalize(self, x):
        return (((x.float() + 1) / 2).clamp(0, 1).repeat(1, 3, 1, 1) - self.mean) / self.std

    def early(self, x):
        x = self.normalize(x); b = self.net
        if self.name == "resnet34": return b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(x)))))
        if self.name == "convnextv2_tiny": return b.stages[0](b.stem(x))
        return b.features[1](b.features[0](x)).permute(0, 3, 1, 2)

    def deep(self, x):
        b = self.net; x = self.normalize(x)
        if self.name == "resnet34":
            x = b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(x)))))
            return b.layer4(b.layer3(b.layer2(x)))
        if self.name == "convnextv2_tiny": return b.forward_features(x)
        return b.norm(b.features(x)).permute(0, 3, 1, 2)


class SoftHabitatReadout(nn.Module):
    """Soft regional moments and the original 1024-to-64-to-2 local head."""
    def __init__(self, channels):
        super().__init__()
        self.projection = nn.Sequential(nn.Conv2d(channels,128,1,bias=False), nn.GroupNorm(8,128), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024,64), nn.GELU(), nn.Linear(64,2))
        self.bank = IndependentPrototypeBank(4,128,sinkhorn_epsilon=.1)

    def forward(self, features, mask):
        local = self.projection(features.float()).float()
        support = (_resize_mask(mask, local.shape[2:]) > .5).float()
        if (support.sum((1,2,3)) == 0).any(): raise ValueError("Feature-mask downsampling erased lesion")
        with torch.autocast(features.device.type, enabled=False):
            descriptors = assignment_features(local, support, "neighborhood3")
            assignments, _ = self.bank(descriptors, support, update_prototypes=False)
            mean, std = regional_moments(local, assignments)
            logits = self.head(torch.cat((mean, std), -1).flatten(1))
        return {"local_logits":logits, "assignments":assignments, "mask_small":support,
                "bank_features":local, "descriptors":descriptors, "region_mean":mean, "region_std":std}

    @torch.no_grad()
    def update_bank(self, outputs):
        if not self.training: raise RuntimeError("EMA is training-only")
        tokens = []; weights = []
        for out in outputs:
            valid = out["mask_small"][:,0] > .5
            tokens.append(out["descriptors"].detach().movedim(1,-1)[valid])
            a, _ = self.bank(out["descriptors"].detach(), out["mask_small"], update_prototypes=False)
            weights.append(a.movedim(1,-1)[valid])
        self.bank.update(torch.cat(tokens), torch.cat(weights))


class SoftHabitatClassifier(nn.Module):
    """Final global-local binary classifier; only the soft-habitat model."""
    def __init__(self, backbone="resnet34", pretrained=False, weights_path=None):
        super().__init__()
        self.name = backbone
        self.adapter = _BackboneAdapter(backbone, pretrained, weights_path)
        self.global_head = nn.Sequential(nn.Linear(2*self.adapter.deep_channels,64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64,2))
        self.habitat = SoftHabitatReadout(self.adapter.early_channels)

    def forward(self, image, mask):
        if image.ndim != 4 or image.shape[1] != 1 or mask.shape != image.shape:
            raise ValueError("Expected image and mask with matching [B,1,H,W] shapes")
        if (mask.flatten(1).sum(1) == 0).any(): raise ValueError("Nonempty masks required")
        with torch.autocast(image.device.type, dtype=torch.bfloat16, enabled=image.is_cuda):
            deep = self.adapter.deep(image)
            roi, roi_mask = crop_lesion_roi(image, mask, size=128, context=1.25)
            early = self.adapter.early(roi)
        with torch.autocast(image.device.type, enabled=False):
            deep = deep.float(); m = _resize_mask(mask, deep.shape[2:])
            vector = torch.cat((deep.mean((2,3)), (deep*m).sum((2,3))/m.sum((2,3)).clamp_min(1)),1)
            global_logits = self.global_head(vector)
            out = self.habitat(early, roi_mask)
            out.update(global_logits=global_logits, logits=(global_logits + out["local_logits"])/2)
        return out

    @torch.no_grad()
    def update_bank(self, outputs):
        self.habitat.update_bank(outputs)
