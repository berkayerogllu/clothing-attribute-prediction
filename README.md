<div align="center">

# Clothing Attribute Prediction

### Predicting garment necklines and closures from cropped product images

**SEN4107 Neural Networks · Group 10 · Track B**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

</div>

---

## Project overview

This project predicts two DeepFashion2 attributes from a garment crop and its category: **neckline type** and **closure type**. The final system combines image features from frozen FashionCLIP and DINOv2 encoders, then trains two task-specific multilayer perceptron (MLP) heads.

![Model pipeline](assets/model_pipeline.svg)

The encoders provide visual representations. Training updates the neckline and closure heads on labeled examples. For categories where a neckline does not apply (shorts, trousers, and skirts), the output omits that field.

## Results

| Evaluation split | Neckline accuracy | Closure accuracy | Mean attribute accuracy |
|---|---:|---:|---:|
| Validation | **77.50%** (403/520) | **84.49%** (632/748) | **81.00%** |
| Local held-out test | **72.78%** (377/518) | **85.52%** (638/746) | **79.15%** |

Mean attribute accuracy is the arithmetic mean of the two task accuracies. It is not the percentage of images for which both predictions are simultaneously correct. The local test split was evaluated once after model selection and was not used for training or tuning. These figures do not represent results on a later course test set.

### Training curve

The plot shows mean training loss and validation accuracy across four seeds in the selected eight-epoch run.

![Training loss and validation accuracy by epoch](assets/validation_curves.png)

## Data and annotation

The annotation CSV uses one row per image with image ID, garment category, pixel-coordinate bounding box (<code>x1</code>, <code>y1</code>, <code>x2</code>, <code>y2</code>), neckline label, closure label, and split. The loader crops the garment from its source image using those coordinates. Blank neckline labels are masked from the neckline loss where that attribute does not apply.

We used the DeepFashion2 category and attribute vocabulary. CLIP suggestions assisted annotation review, while uncertain records were checked against the image and crop. The image dataset is not included in this public repository. Use a dataset you have permission to access.

## Model and training

- Two fixed views are used: the full garment crop and its upper 46%.
- Frozen FashionCLIP and DINOv2-base encoders produce normalized image features.
- The views and encoders are concatenated into a 2,560-dimensional representation.
- Separate MLP heads predict neckline (15 classes) and closure (7 classes).
- Each head uses LayerNorm, dropout, a 256-unit hidden layer with GELU, and a task-specific output layer.
- Four seeds are trained for 8 epochs with AdamW, batch size 64, learning rate 0.0006, weight decay 0.05, cosine decay, weighted cross-entropy, and label smoothing 0.03.
- The active inference route averages four members for closure and blends neckline predictions with a FashionCLIP reference.

### Hyperparameter comparisons

| Setting | Validation mean accuracy |
|---|---:|
| Learning rate 0.0003 / 0.0006 / 0.0012 / 0.0024 | 80.77 / 80.90 / 80.80 / 80.59% |
| Weight decay 0.005 / 0.01 / 0.025 / 0.05 | 80.90 / 80.90 / 80.90 / 81.00% |
| Epochs 8 / 12 / 16 / 24 | 81.00 / 80.43 / 80.40 / 80.26% |
| Batch size 32 / 64 / 128 | 79.95 / 81.00 / 80.44% |

Each sweep changed one setting while keeping the other recorded settings fixed. The selected setting uses 8 epochs, learning rate 0.0006, weight decay 0.05, and batch size 64.

[Browse the experiment logs](experiments/) for the original validation summaries and per-epoch metrics, including the CNN baseline, encoder comparisons, crop ratio, and class weighting. Earlier model runs used different dataset splits. Compare models on the same split when interpreting changes in accuracy.

## Quick start

### Install

Use Python 3.10 or newer. Install PyTorch for your platform, then install the project dependencies:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
~~~

### Included checkpoints

The selected project weights are included here:

- <code>models/experiments/high_neck_refit_2026-11-30/candidate.pt</code>
- <code>models/experiments/combined_2026-11-30/ensemble/ensemble.pt</code>

Inference also needs the pinned FashionCLIP and DINOv2 encoder snapshots. They are separate pretrained models and are not copied into this repository. See the setup notes below before running inference.

### Run predictions

Prepare a CSV with <code>image_id</code>, a category column (<code>type</code>, <code>category_id</code>, or <code>df2_class</code>), and optional <code>x1</code>, <code>y1</code>, <code>x2</code>, <code>y2</code> crop coordinates. Put matching images in a folder or ZIP file.

~~~bash
python scripts/export_submission.py \
  --metadata /path/to/test.csv \
  --images /path/to/test_images \
  --output G10_B_submission.json
~~~

The exporter writes a JSON list with <code>image_id</code>, <code>category_id</code>, and <code>attributes</code>. It preserves IDs and category numbers, converts DeepFashion2 category names to their IDs, and omits <code>neckline</code> for categories 7, 8, and 9. Add <code>--already-cropped</code> if the images are already cropped.

The inference script uses the Hugging Face cache in local-only mode. Download the exact revisions once:

~~~bash
python - <<'PYCODE'
from huggingface_hub import snapshot_download
snapshot_download("patrickjohncyh/fashion-clip", revision="7e3ba62ce16b379a1ab479346b66f192e76f51b7")
snapshot_download("facebook/dinov2-base", revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415")
PYCODE
~~~

These encoder downloads are separate from the two project checkpoints in this repository.

## Train with your own labeled data

Provide a dataset directory containing <code>data.csv</code> with the required columns and <code>split</code> values (<code>train</code>, <code>validation</code>, <code>test</code>), plus an <code>images.zip</code> containing the referenced images. The training script uses train and validation rows only.

~~~bash
python train.py \
  --data /path/to/dataset \
  --reference-checkpoint models/experiments/combined_2026-11-30/ensemble/ensemble.pt \
  --output runs/track_b_training
~~~

Training requires the pinned FashionCLIP and DINOv2 snapshots. Checkpoints and validation logs are written under the output directory.

## Repository contents

~~~text
train.py                         Training pipeline
scripts/export_submission.py     Track B inference and JSON export
models/                          Selected project checkpoints
assets/                           Architecture diagram and learning curve
experiments/                      Validation summaries and training logs
reports/report.pdf                Project report
~~~

The public repository excludes the image dataset, course test images, and generated submission files. Source images are not redistributed here.

## Limitations

The split is image-level rather than product-level, so related products may appear in more than one split. Interpret validation results with that limitation in mind. The public repository does not redistribute the source images.

## Reference

The category and attribute vocabulary follows DeepFashion2:

> Ge, Y., Zhang, R., Wang, X., Tang, X., and Luo, P. “DeepFashion2: A versatile benchmark for detection, pose estimation, segmentation and re-identification of clothing images.” CVPR, 2019.

## Team

**Emre Develi (2200836)** · **Şükrü Berkay Eroğlu (2200354)** · Group 10
