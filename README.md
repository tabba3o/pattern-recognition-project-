# CamVid Semantic Segmentation

20-class semantic segmentation on the [CamVid](http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/) dataset using a UNet with a pretrained ResNet-34 encoder, trained with combined Cross-Entropy + Dice loss and scale-jitter augmentation.

> **Milestone 2 — Pattern Recognition Project**  
> Princess Sumaya University for Technology (PSUT)

---

## Results

| Metric | Score |
|---|---|
| **mIoU** | **0.6489** |
| fwIoU | 0.8430 |
| Pixel Accuracy | 0.9071 |
| Best Val mIoU | 0.7107 (epoch 109) |

### Per-Class IoU (Test Set)

| Class | IoU | Class | IoU |
|---|---|---|---|
| Sky | 0.933 | VegetationMisc | 0.634 |
| Road | 0.922 | OtherMoving | 0.600 |
| Building | 0.869 | Pedestrian | 0.600 |
| Sidewalk | 0.824 | LaneMkgsDriv | 0.611 |
| Car | 0.745 | RoadShoulder | 0.581 |
| Bicyclist | 0.743 | ParkingBlock | 0.542 |
| TrafficLight | 0.713 | SUVPickupTruck | 0.508 |
| Tree | 0.797 | Misc_Text | 0.424 |
| Wall | 0.658 | Truck_Bus | 0.316 |
| Fence | 0.654 | Column_Pole | 0.304 |

---

## Model Architecture

- **Backbone:** ResNet-34 (ImageNet pretrained)
- **Architecture:** UNet encoder-decoder with skip connections
- **Decoder:** 4× UpBlocks (ConvTranspose2d + DoubleConv), Dropout2d(0.1) before classifier
- **Head:** 1×1 Conv → 20 classes
- **Input resolution:** 360×480

```
Input → ResNet-34 Encoder → [e0, e1, e2, e3, e4]
                                        ↓
                               Decoder (up4→up3→up2→up1)
                                        ↓
                               Classifier → [B, 20, H, W]
```

---

## Dataset

**CamVid** — Cambridge-driving Labeled Video Database. 20 classes selected from the original 32 based on pixel-frequency analysis of the training set. Classes with < 0.01% pixel presence were excluded and mapped to `IGNORE_INDEX = 255`.

| Split | Images |
|---|---|
| Train | 367 |
| Val | 101 |
| Test | 233 |

Download via Kaggle:
```bash
kagglehub.dataset_download("carlolepelaars/camvid")
```

---

## Installation

```bash
git clone https://github.com/tabba3o/pattern-recognition-project-
cd pattern-recognition-project-
pip install torch torchvision kagglehub pillow numpy matplotlib
```

---

## Usage

All configuration is done via plain variable assignment at the top of the training cell — no argparse, Colab-compatible.

**Key config options:**
```python
MODEL_NAME   = "unet"        # "unet" | "deeplabv3plus"
NUM_EPOCHS   = 150
BATCH_SIZE   = 64
LR           = 1e-3
IMG_SIZE     = (360, 480)
DATA_ROOT    = "/kaggle/input/camvid/CamVid"
```

**Run cells in order:**
1. Shared constants
2. Dataset
3. Loss functions
4. Metrics
5. Model architecture
6. Training — calls `train()`
7. Evaluation — calls `evaluate_test_set()`

Checkpoints are saved to `checkpoints/` and training logs to `logs/`.

---

## Training Details

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Encoder LR | 1×10⁻⁴ |
| Decoder LR | 1×10⁻³ |
| Weight decay | 1×10⁻⁴ |
| LR schedule | Cosine annealing (η_min = 1×10⁻⁶) |
| Loss | 0.5 × CE + 0.5 × Dice |
| Class weights | Median-frequency balancing |
| Mixed precision | FP16 (PyTorch AMP) |
| Gradient clipping | max norm = 1.0 |
| Early stopping | patience = 15 (val mIoU) |

### Augmentation (train only)

| Transform | Details |
|---|---|
| Scale-jitter crop | Scale ∈ [0.5, 2.0], random H×W crop |
| Horizontal flip | p = 0.5 |
| Color jitter | Brightness/contrast/saturation ∈ [0.75, 1.25] |
| Random rotation | ±10°, p = 0.2 |

---

## Training Curves

![Training Curves](outputs/eval/training_curves.png)

---

## Project Structure

```
├── unet_pattern_project.ipynb   # Main notebook
├── checkpoints/
│   └── unet_best.pth            # Best model checkpoint
├── logs/
│   └── unet_training_log.json   # Epoch-by-epoch metrics
└── outputs/
    └── eval/
        ├── training_curves.png
        ├── per_class_iou.png
        ├── qualitative_results.png
        └── test_results.json
```

---

## License

For academic use only — PSUT Pattern Recognition course project.
