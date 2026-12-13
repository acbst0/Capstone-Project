# DEM-Vision: Elevation from Satellite Images

DEM-Vision is a U-Net that predicts a **Digital Elevation Model (DEM)** from a single RGB satellite image. It is our SWE Capstone Project at İstinye University.

You give it a 256 × 256 Landsat 9 RGB tile (30 m per pixel, about 7.7 km × 7.7 km). It returns a 256 × 256 height map in metres, measured from the lowest point of that tile.

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-acbst%2FDEM--Vision-yellow)](https://huggingface.co/acbst/DEM-Vision)
[![Dataset DOI](https://img.shields.io/badge/Dataset-10.5281%2Fzenodo.14647632-blue)](https://doi.org/10.5281/zenodo.14647632)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c)

![Satellite image, true relative elevation, model prediction](assets/prediction_cell23.png)
<sub>Tile `cell_23`, left to right: the Landsat 9 input, the real elevation and the model's prediction (heights in metres above the tile minimum). On this tile: MAE 44.88 m, RMSE 58.57 m.</sub>

---

## Contents

- [Repository layout](#repository-layout)
- [Dataset](#dataset)
- [Model](#model)
- [Training](#training)
- [Results](#results)
- [Getting started](#getting-started)
- [Using the trained model](#using-the-trained-model)
- [Limitations and next steps](#limitations-and-next-steps)
- [Team](#team)
- [Citation and credits](#citation-and-credits)

## Repository layout

```
.
├── unet.ipynb   # the whole pipeline: model, data checks, dataset, training, inference
├── assets/      # figures used in this README
└── README.md
```

The notebook runs from top to bottom:

| Cells | What they do |
|-------|--------------|
| 0–6   | Build the model piece by piece (`DoubleConv` → `EncoderBlock` → `Encoder` → `DecoderBlock` → `Decoder` → `UNet`) and check each output shape |
| 7–13  | Look at the raw GeoTIFFs (size, bands, data type, CRS, value range) and match each satellite tile to its DEM tile by cell id |
| 14–18 | `TerrainDataset` and `DataLoader` |
| 19–22 | First training run: 10 epochs from scratch, saves `checkpoints/last_checkpoint.pth` |
| 23    | Compares the prediction with the real elevation on tile `cell_23` (MAE / RMSE) |
| 24, 27 | Runs the model on an image from outside the dataset |
| 26    | Second run: continues from epoch 10 up to epoch 31 with early stopping, saves `best_continued_checkpoint.pth` |

## Dataset

We use the **Satellite-to-DEM Translation Dataset: Landsat, Sentinel, and 30 m DEMs of the Iberian Peninsula** (Leyva Santarén, Ortega Hortas & de Moura Ramos, Universidade da Coruña, 2025).

- **Download:** [zenodo.org/records/14647632](https://zenodo.org/records/14647632). It is one zip file, `Satellite_to_DEM_Iberian_Peninsula_30m.zip` (6.3 GB).
- **License:** CC BY 4.0
- **Region:** the Iberian Peninsula (Spain and Portugal)
- **Tiles:** 10,237 non-overlapping tiles of 256 × 256 pixels in each folder, in projection EPSG:3035

| Folder | File name | Source | Bands | Type |
|--------|-----------|--------|-------|------|
| `landsat_images/`  | `landsat9_cell_<id>.tif`    | Landsat 9 L2 C2 T1 surface reflectance, Jun 2022 – Sep 2024 | 3 (RGB) | `uint8` |
| `sentinel_images/` | `sentinel2_cell_<id>.tif`   | Sentinel-2 MSI L2A, Jun 2023 – Aug 2024, resampled to 30 m | 3 (RGB) | `uint8` |
| `original_dem/`    | `original_DEM_cell_<id>.tif`| Copernicus DEM GLO-30 | 1 | `float32` (metres) |

Tiles that share the same `<id>` cover exactly the same area. The notebook pairs **Landsat 9 → DEM** this way and finds all 10,237 pairs. The Sentinel-2 tiles are not used yet.

**Preprocessing** (in `TerrainDataset`):

- Satellite image: `uint8 / 255` → `float32` values from 0 to 1, shape `[3, 256, 256]`
- DEM: `dem - dem.min()`, so every tile is a height in metres above its own lowest pixel, shape `[1, 256, 256]`

The model learns the **shape of the terrain inside a tile**, not the height above sea level.

## Model

This is a standard U-Net (Ronneberger et al., 2015) with batch norm and one output channel for regression.

```
Input  3×256×256
  │ Encoder   DoubleConv + MaxPool   64 → 128 → 256 → 512   (skip connections kept)
  │ Bottleneck DoubleConv            512 → 1024   at 16×16
  │ Decoder   ConvTranspose2d ×2 + concat skip + DoubleConv   512 → 256 → 128 → 64
  │ Head      1×1 Conv               64 → 1
Output 1×256×256   (height in metres)
```

- `DoubleConv` = (Conv 3×3, no bias → BatchNorm → ReLU) × 2, with padding 1 so the size stays the same
- The output layer has no activation, so the network predicts heights directly

## Training

| Setting | Value |
|---------|-------|
| Loss | MSE |
| Optimizer | Adam, lr = 1e-4 |
| Batch size | 2 (5,119 steps per epoch) |
| Precision | Mixed precision (fp16 autocast + `GradScaler`) |
| Hardware | One CUDA GPU, PyTorch 2.11 + CUDA 12.8 |
| Epoch time | about 11–15 min |
| Run 1 | Epochs 1–10 from scratch → `last_checkpoint.pth` |
| Run 2 | Continues from epoch 10 for up to 21 more epochs, with early stopping (patience 3) → `best_continued_checkpoint.pth` |

The checkpoint is written to a temporary file first and then renamed, so an interrupted save cannot corrupt the last good model. Training also stops if the loss becomes NaN or Inf.

## Results

These are the average MSE values over the **training set** at the end of each epoch. RMSE is the square root of that average.

| Epoch | MSE (m²) | RMSE (m) |
|------:|---------:|---------:|
| 1  | 60,030 | 245.0 |
| 5  | 26,463 | 162.7 |
| 10 | 20,026 | 141.5 |
| 15 | 16,388 | 128.0 |
| 20 | 14,160 | 119.0 |
| 25 | 11,954 | 109.3 |
| 30 | 10,317 | 101.6 |
| **31** | **10,197** | **101.0** |

The loss went down in every epoch, so early stopping never triggered. Training ended because it reached the planned 31 epochs. The model on Hugging Face is the epoch 31 checkpoint.

On a single example, tile `cell_23`, we get **MAE 44.88 m**, **RMSE 58.57 m** and a mean bias of +12.82 m.

> All of these numbers come from training data. The notebook does not have a separate validation or test split yet, so they show that the model is learning. They do not show how well it works on new areas. See [Limitations](#limitations-and-next-steps).

## Getting started

```bash
git clone https://github.com/acbst0/Capstone-Project.git
cd Capstone-Project

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install PyTorch for your CUDA version from https://pytorch.org first, then:
pip install rasterio numpy matplotlib pillow jupyter huggingface_hub
```

1. Download the zip from [Zenodo](https://zenodo.org/records/14647632) and extract it. You should end up with `landsat_images/`, `sentinel_images/` and `original_dem/` in one folder.
2. Open `unet.ipynb` and set `root = Path(".../data")` (cells 7 and 12) to that folder.
3. Run the cells in order. Cell 22 trains from scratch. Cell 26 continues from the saved checkpoint.

## Using the trained model

The trained weights are on Hugging Face: **[acbst/DEM-Vision](https://huggingface.co/acbst/DEM-Vision)**. The file is `best_continued_checkpoint.pth` (373 MB).

```python
import numpy as np
import torch
from PIL import Image
from huggingface_hub import hf_hub_download

# First run the model cells (0–5) of unet.ipynb, or copy the classes from them, so that UNet exists

path = hf_hub_download("acbst/DEM-Vision", "best_continued_checkpoint.pth")
ckpt = torch.load(path, map_location="cpu", weights_only=True)

model = UNet()
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

img = Image.open("tile.png").convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

with torch.no_grad():
    height = model(x)[0, 0].numpy()   # metres above the tile's lowest point
```

Besides `model_state_dict`, the checkpoint also stores `optimizer_state_dict`, `scaler_state_dict`, `epoch`, `loss`, `best_loss`, `best_epoch` and `target_mode = "per_tile_min_subtracted_meters"`.

For good results, the input should look like the training data: RGB, about 30 m per pixel and 256 × 256 pixels. If you shrink a high-resolution photo down to 256 × 256, the scale no longer matches.

## Limitations and next steps

- **No held-out evaluation yet.** We need a train / validation / test split, ideally split by region so that neighbouring tiles do not leak between sets. Then we can report MAE and RMSE on unseen data.
- **Heights are relative.** Each tile starts from 0, so the model cannot tell absolute altitude.
- **Only Landsat is used.** The Sentinel-2 tiles are in the same dataset and could be added as more inputs or used for comparison.
- **The loss is plain MSE.** Gradient or slope losses and attention blocks gave better DEMs in the dataset authors' paper (see below). Both are worth trying.
- **The code lives in a notebook.** Moving the model and dataset into `.py` files would make reuse and inference easier.

## Team

| Name | Student ID | GitHub |
|---|---|---|
| Ahmet Cemil Bostanoğlu | 220911760 | [@acbst0](https://github.com/acbst0) |
| İlyas Güney | 2309111030 | [@exhilarin](https://github.com/exhilarin) |

Software Engineering, İstinye University. Capstone Project, 2026–2027.

## Citation and credits

**Dataset.** If you use this work, please cite the dataset:

```bibtex
@dataset{leyva_2025_sat2dem,
  author    = {Leyva Santarén, Saúl and Ortega Hortas, Marcos and de Moura Ramos, José Joaquim},
  title     = {Satellite-to-DEM Translation Dataset: Landsat, Sentinel, and 30 m DEMs of the Iberian Peninsula},
  year      = {2025},
  publisher = {Zenodo},
  version   = {v1},
  doi       = {10.5281/zenodo.14647632},
  url       = {https://doi.org/10.5281/zenodo.14647632}
}
```

Related paper by the dataset authors: Leyva, S., Ortega, M., & de Moura, J. (2026). *Deep Learning Approaches to DEM Generation: Attention Mechanisms and Gradient-Based Loss Function.* PFG – Journal of Photogrammetry, Remote Sensing and Geoinformation Science. [doi:10.1007/s41064-026-00393-y](https://doi.org/10.1007/s41064-026-00393-y). Their code: [saulleyva/Sat2DEM](https://github.com/saulleyva/Sat2DEM).

**Data sources.** Contains modified Copernicus Sentinel data. Landsat 9 imagery courtesy of the U.S. Geological Survey. The Copernicus DEM GLO-30 contains data produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018.

**Architecture.** Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI.
