# Soft-habitat model

**仅包含最终模型代码。**本文件夹没有训练队列、绘图、统计分析、数据划分、实验结果或数据文件。

Model-only implementation of the final soft-habitat global–local classifier for 2D binary image classification.

## Files

- `soft_habitat.py`: the complete model, standalone regional readout, shared backbone adapters, prototype bank and required tensor operations.
- `requirements.txt`: the tested PyTorch, torchvision and timm versions.
- `.gitignore`: excludes local bytecode, environments and checkpoints.
- `README.md`: this usage guide.

## Installation

Use Python 3.11 and an appropriate PyTorch runtime for the target CPU/GPU.

```bash
python -m pip install -r requirements.txt
```

No data, weights or third-party source repositories are included. ResNet-34 and Swin V2-Tiny use torchvision; ConvNeXt V2-Tiny uses timm.

## Complete classifier

```python
import torch
from soft_habitat import SoftHabitatClassifier

# No network access or weight download for this interface example.
model = SoftHabitatClassifier(backbone="resnet34", pretrained=False)
model.train()

image = torch.rand(2, 1, 224, 224) * 2 - 1
mask = torch.zeros_like(image)
mask[:, :, 50:170, 60:160] = 1
out = model(image, mask)
print(out["logits"].shape)       # [2, 2]
print(out["assignments"].shape)  # [2, 4, 32, 32]
```

Supported backbones: `resnet34`, `convnextv2_tiny`, `swin_v2_t`.

Inputs are single-channel 2D views in `[-1, 1]` with matching nonempty binary lesion masks. The formal input view is 224 × 224; the internal mask-guided ROI is 128 × 128. The mask is not a fourth encoder image channel. The example uses random weights and synthetic inputs and is not an experiment result.

## Official backbone pretraining

```python
model = SoftHabitatClassifier("convnextv2_tiny", pretrained=True)

# Alternatively, use an already downloaded official backbone checkpoint.
model = SoftHabitatClassifier(
    "convnextv2_tiny", pretrained=True,
    weights_path="weights/convnextv2_tiny_1k_224_ema.pt",
)
```

With `pretrained=True`, missing official weights are downloaded to the PyTorch hub checkpoint cache. Known official SHA-256 values are verified. `weights_path` refers to the **official backbone pretraining** file, not a trained complete-classifier checkpoint.

## Standalone soft-habitat readout

```python
from soft_habitat import SoftHabitatReadout

readout = SoftHabitatReadout(channels=96)
readout.train()
features = torch.randn(2, 96, 32, 32)
roi_mask = torch.zeros(2, 1, 128, 128)
roi_mask[:, :, 20:110, 30:100] = 1
local = readout(features, roi_mask)
print(local["local_logits"].shape)  # [2, 2]
```

Four soft regions each provide 128 means and 128 centred standard deviations, yielding a 1024-dimensional vector for the local head. Neighbourhood descriptors determine assignment; original projected feature values supply the regional moments. Global and local logits are averaged equally in the complete classifier.

## Prototype state and checkpoints

The shared prototypes are buffers, initialized from the first training foreground descriptors. After an optimizer step, call `model.update_bank([out])`, or `readout.update_bank([local])` for the standalone module. Supply all micro-batch outputs for one effective batch together. The update uses detached descriptors and detached soft weights, EMA momentum 0.99, L2 normalization and the implemented duplicate-centre safeguard. Do not call it during evaluation. The assignment temperature is 0.1; the historical internal name `sinkhorn_epsilon` does not imply Sinkhorn balancing in this model.

The formal classification objective is fused cross-entropy plus 0.25 times each branch's cross-entropy. This repository supplies the model API, not a training driver.

Load an existing complete-classifier state dictionary with:

```python
model = SoftHabitatClassifier("convnextv2_tiny", pretrained=False)
state = torch.load("trained_classifier.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state, strict=True)
model.eval()
```

A newly constructed, uninitialized bank cannot be used in evaluation mode. Use a properly initialized/trained state dictionary; do not initialize it on evaluation images. Historical formal soft-habitat classifier state keys are retained. All three backbones were checked against existing formal checkpoints and fixed-input reference outputs.

## Scope and license

This is the final soft-habitat model only. Alternative regional modules and image-only comparison networks are not included. The model returns logits and regional diagnostics; it does not establish biological tissue identity, clinical readiness or 3D effectiveness.

The authors have not yet assigned a license to this custom-code release. Third-party frameworks and weights retain their own terms. In particular, the [official ConvNeXt V2 repository](https://github.com/facebookresearch/ConvNeXt-V2#license) distinguishes MIT code from CC BY-NC pretrained/fine-tuned weights. Do not infer a blanket MIT license for this package or its weights.
