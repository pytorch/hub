---
layout: hub_detail
background-class: hub-background
body-class: hub
category: researchers
title: Sparrow
summary: Detect objects in 80 COCO categories and save each instance as a transparent cutout.
image: sparrow_bird.jpg
author: Solenvo
tags: [vision]
github-link: https://github.com/Solenvo/sparrow
github-id: Solenvo/sparrow
featured_image_1: sparrow_bird.jpg
featured_image_2: sparrow_plant_mask.jpg
accelerator: cuda-optional
demo-model-link: https://huggingface.co/spaces/Solenvo/sparrow
---

### Cut out the bird

This example uses Python 3.10 or later, PyTorch 2.6 or later, a matching torchvision build, NumPy, Pillow and PyYAML. On first use, Sparrow downloads the weights and checks their SHA-256 digest.

```python
import torch

model = torch.hub.load(
    "Solenvo/sparrow:v1.0.2", "sparrow", pretrained=True,
    device="cpu", backend="pytorch", trust_repo=True,
)
photo = (
    "https://raw.githubusercontent.com/Solenvo/sparrow/"
    "v1.0.2/docs/media/scene_sparrow_raw.jpg"
)
result = model(photo, imgsz=640, rect=False, conf=0.35)[0]
result.save("prediction.jpg")
cutouts = result.crops(mask_cutout=True, save_dir="cutouts")
for obj in cutouts:
    print(obj["name"], obj["saved_path"])
```

Open `prediction.jpg` to see the detections. In `cutouts/`, the bird, potted plant and cup each have a transparent PNG. The bird occupies about 35% of its bounding box. The mask lets you keep the wings and remove the background between them.

### Model Description

Sparrow predicts a bounding box, class and mask for each object. At 640 × 640, the network builds 32 shared mask prototypes on a 160 × 160 grid. Each detection has its own set of coefficients for combining those prototypes into a mask.

To see where model size matters, replace `"sparrow"` with `"sparrow_l"` and inspect the plant cutout. The compact model includes much of the cup in front of the pot. Sparrow-L follows the visible edge of the pot more closely.

| Hub entry point | Parameters | Box AP | Mask AP |
|:---|---:|---:|---:|
| `sparrow` | 2.72M | 40.37 | 34.86 |
| `sparrow_scratch` | 2.79M | 38.32 | 32.73 |
| `sparrow_l` | 13.67M | 45.92 | 39.82 |

The authors evaluated all 5,000 COCO val2017 images at 640 × 640 with one view. AP averages IoU thresholds from 0.50 to 0.95. The compact distilled model uses the v5 box scorer. The two models trained from scratch use v4. The example uses a higher confidence threshold for display.

Code and pretrained weights are available under Apache 2.0.

### References

[Architecture](https://sparrow.solenvo.com/docs/architecture/) · [Evaluation protocol](https://sparrow.solenvo.com/docs/validation/) · [Model card](https://huggingface.co/Solenvo/sparrow)
