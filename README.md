# Soft-Habitat pooling for lesion classification using regional feature dispersion

This repository contains the PyTorch model for 2D binary classification of localized lesions. It provides the full classifier and a regional readout that can be attached to aligned feature maps. The default `context` setting implements Soft-Habitat. The optional `mass` setting implements the weighting ablation in Table 4.

**Version change.** The [earlier implementation](https://github.com/chengelin/Soft-habitat/tree/bab3aa5dec4366ad82a5871a30ef1c59afd511ae) concatenated four regional summaries into a 1,024-dimensional feature vector. This version projects regional dispersion to 64 features and uses a 192-dimensional local classifier input. The earlier readout, checkpoints and single-map interface are incompatible with this version.

## Install

Use a separate Python 3.11 environment. Install the matching PyTorch and torchvision builds for your platform, then run the following in the repository root.

```bash
python -m pip install -r requirements.txt
```

The study used Python 3.11, PyTorch 2.9.1, torchvision 0.24.1 and timm 0.9.12. The encoder runs in FP32 on CPU and uses BF16 autocast on CUDA. Use a BF16-capable GPU for the CUDA path.

## Run a local check

The example uses synthetic inputs and a randomly initialized frozen encoder. It runs offline and checks the interface only. Run this snippet in Python from the repository root.

```python
import torch
import torch.nn.functional as F
from soft_habitat import SoftHabitatClassifier

model = SoftHabitatClassifier("convnextv2_tiny", pretrained=False, seed=42)
model.train()  # The encoder remains frozen and in evaluation mode.
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=2e-4, weight_decay=1e-4,
)
images = torch.rand(4, 1, 224, 224) * 2 - 1
masks = torch.zeros_like(images)
masks[:, :, 48:174, 56:168] = 1
labels = torch.tensor([0, 1, 0, 1])

# One optimizer step with two microbatches. The study used up to 16 examples per step.
optimizer.zero_grad(set_to_none=True)
bank_inputs = []
for x, m, y in zip(images.split(2), masks.split(2), labels.split(2)):
    out = model(x, m)
    loss = (F.cross_entropy(out["logits"], y)
            + 0.25 * F.cross_entropy(out["global_logits"], y)
            + 0.25 * F.cross_entropy(out["local_logits"], y))
    (loss * len(y) / len(labels)).backward()
    bank_inputs.append({k: out[k].detach() for k in ("descriptors", "mask_small")})

torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
model.update_bank(bank_inputs)  # Exactly once after a successful step.

model.eval()
with torch.no_grad():
    result = model(images[:2], masks[:2])
    assert result["logits"].shape == (2, 2)
    assert result["readout_vector"].shape == (2, 192)
    assert result["regional_contrast"].shape == (2, 64)
    torch.testing.assert_close(result["assignments"].sum(1, keepdim=True), result["mask_small"])
    print(result["logits"].softmax(dim=1))
```

The bank initializes from the first **training** microbatch, which must contain at least four foreground feature locations across the batch. The classification path is differentiable through the soft assignments. After each optimizer step, `update_bank` uses the saved descriptors and masks to recompute detached memberships for all microbatches. The bank applies a normalized exponential moving average with momentum 0.99 and checks for duplicate centers. Evaluation requires a fitted bank and never updates it. Never use selection, calibration or test images to initialize prototypes.

## Inputs and outputs

Pass a float grayscale image in `[-1, 1]` and an aligned, nonempty binary lesion mask, both shaped `[B, 1, 224, 224]`. The model derives a 128 × 128 ROI from the mask. It runs both views through the same frozen encoder. Images must already have the study's modality-specific preprocessing and localization. Input masks must be supplied by the caller.

| Output | Shape for the study encoders | Meaning |
|---|---|---|
| `logits` | B × 2 | Arithmetic mean of global and local logits before softmax |
| `global_logits`, `local_logits` | B × 2 each | Branch predictions |
| `assignments` | B × 4 × 32 × 32 | Memberships on the cropped ROI grid, zero outside the resized mask |
| `region_mean`, `region_std` | B × 4 × 128 each | Membership-weighted channel statistics |
| `mass_prior` | B × 4 | Fraction of the total membership mass in each region |
| `attention_weights` | B × 4 × 4 | Per-head regional weights, with heads along dimension 1 |
| `regional_contrast` | B × 64 | Projected dispersion vector |
| `readout_vector` | B × 192 | Whole-lesion embedding, image context and dispersion |

The class-1 ranking score in the study was `logits[:, 1] - logits[:, 0]`. Softmax gives uncalibrated probabilities. Region indices are local to each fitted model. Membership maps describe learned features and have no assigned tissue labels.

## Use the readout with your own feature extractor

The stem and first-stage maps share their spatial grid and channel count. The ROI mask may have a higher spatial resolution. Supply a 64-dimensional global context vector for each image. The readout produces local classification logits. The full classifier also computes the global logits and fuses the branches.

```python
import torch
from soft_habitat import SoftHabitatReadout

readout = SoftHabitatReadout(channels=96, weighting="context", seed=42)
stem, stage1 = torch.randn(2, 96, 32, 32), torch.randn(2, 96, 32, 32)
roi_mask = torch.zeros(2, 1, 128, 128)
roi_mask[:, :, 20:108, 22:106] = 1
context = torch.randn(2, 64)
out = readout((stem, stage1), roi_mask, context)
assert out["local_logits"].shape == (2, 2)
```

Use the same training-only update sequence for a standalone readout. The full classifier seeds the encoder, shared projection and heads. For standalone experiments, set `torch.manual_seed` before building the extractor and readout to control the shared projection initialization.

## Study configuration and checkpoints

| Argument | Options |
|---|---|
| `backbone` | `"convnextv2_tiny"` (default) or `"swin_v2_t"` |
| `weighting` | `"context"` (199,496 trainable parameters) or `"mass"` (178,372) |
| `seed` | The manuscript reports seeds 42 and 43 |
| `pretrained` | `True` loads the official encoder weights, downloading them to the torch cache if needed |
| `weights_path` | A local path to the corresponding official encoder weights. This takes precedence over automatic download. |

For a study configuration use `SoftHabitatClassifier("swin_v2_t", pretrained=True, weighting="context", seed=42)`, for example. The loader verifies the full SHA-256 digest before deserializing the official weights. The pinned download locations and hashes are in `PRETRAINED` in [soft_habitat.py](soft_habitat.py).

- [ConvNeXt V2-Tiny ImageNet-1K weights](https://dl.fbaipublicfiles.com/convnext/convnextv2/im1k/convnextv2_tiny_1k_224_ema.pt) via the [ConvNeXt V2 project](https://github.com/facebookresearch/ConvNeXt-V2)
- [Swin V2-Tiny ImageNet-1K weights](https://download.pytorch.org/models/swin_v2_t-b137f0e2.pth) via [torchvision](https://github.com/pytorch/vision)

Save `backbone`, `weighting` and the complete `state_dict()` together. Always restore the same weighting mode, as the two variants share state keys. A full state includes both the encoder and the prototype buffers.

```python
# Continue from the complete classifier example above.
checkpoint = {"backbone": model.name, "weighting": model.weighting,
              "state": model.state_dict()}
torch.save(checkpoint, "example.pt")
saved = torch.load("example.pt", map_location="cpu", weights_only=True)
restored = SoftHabitatClassifier(saved["backbone"], weighting=saved["weighting"])
restored.load_state_dict(saved["state"], strict=True)
restored.eval()
```

For a study checkpoint that omits the frozen encoder, first construct the model with the matching verified pretrained weights and weighting mode. Then call `model.load_head_state_dict(state)` with the head-only state dictionary, followed by `model.eval()`.

## Scope

This model-only release consolidates the inference and training-time model operations from the research implementation. The study fitted separate classifiers for each cohort. The repository contains no patient records, images, masks, data preparation code, split files, trained checkpoints, training queue, analysis scripts or plotting utilities. It does not reproduce the full experimental pipeline. The paper describes the evaluation protocol and provides aggregate results in supplementary tables.
