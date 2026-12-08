#!/usr/bin/env python3
"""Train the SEN4107 Track B model for Group 10.

Emre Develi (2200836) and Şükrü Berkay Eroğlu (2200354).
Python dependencies: torch==2.8.0, transformers==4.57.6, Pillow==11.3.0.
Run with --help for dataset, encoder, and output options.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import zipfile
from pathlib import Path
from typing import Any, Callable, TypedDict

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor


FASHION_ENCODER = "patrickjohncyh/fashion-clip"
FASHION_REVISION = "7e3ba62ce16b379a1ab479346b66f192e76f51b7"
SHAPE_ENCODER = "facebook/dinov2-base"
SHAPE_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
UPPER_FRACTION = 0.46
MEMBER_SPECS = ((711, 0.08), (712, 0.16), (713, 0.22), (714, 0.12))
EPOCHS = 8
BATCH_SIZE = 64
LEARNING_RATE = 0.0006
WEIGHT_DECAY = 0.05
MIN_LEARNING_RATE = 0.000075
LABEL_SMOOTHING = 0.03

NECKLINES = [
    "round", "v_neck", "scoop", "square", "boat", "sweetheart", "halter",
    "one_shoulder", "off_shoulder", "turtleneck", "cowl", "asymmetric",
    "u_neck", "high", "sling",
]
CLOSURES = ["zipper", "button", "pullover", "tie", "snap", "hook", "tie belt"]

REQUIRED_COLUMNS = {
    "image_id",
    "df2_class",
    "x1",
    "y1",
    "x2",
    "y2",
    "neckline_type",
    "closure_type",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class GarmentSample(TypedDict):
    image: Any
    image_id: str
    category: str
    bbox_xyxy: tuple[float, float, float, float]
    neckline_type: str | None
    closure_type: str | None
    split: str | None


class GarmentDataset:
    """Load labeled garment crops without extracting either image archive.

    The CSV must use the project's ``image_id``, ``df2_class``, bbox, and
    attribute columns. Blank neckline values are returned as ``None`` so a
    neckline loss can ignore garments without a neckline. Attribute strings
    are otherwise preserved exactly (including the ``tie belt`` closure).
    """

    def __init__(
        self,
        annotations_csv: str | Path,
        image_archives: list[str | Path] | None = None,
        transform: Callable[[Image.Image], Any] | None = None,
        crop: bool = True,
        split: str | None = None,
    ) -> None:
        self.annotations_csv = Path(annotations_csv)
        if image_archives is None:
            image_archives = sorted(
                (self.annotations_csv.parents[2] / "raw" / "images").glob("*.zip"),
                key=lambda path: path.name,
            )
        self.image_archives = [Path(path) for path in image_archives]
        if not self.image_archives:
            raise FileNotFoundError("No image ZIP archives were provided or found.")
        self.transform = transform
        self.crop = crop
        self._zip_handles: dict[str, zipfile.ZipFile] = {}

        with self.annotations_csv.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            fields = set(reader.fieldnames or [])
            missing = REQUIRED_COLUMNS - fields
            if missing:
                raise ValueError("Annotation CSV is missing columns: " + ", ".join(sorted(missing)))
            if split is not None and "split" not in fields:
                raise ValueError("Annotation CSV is missing the split column.")
            self.rows = [row for row in reader if split is None or row["split"] == split]
            if split is not None and not self.rows:
                raise ValueError(f"No annotation rows for split={split!r}.")

        ids = [row["image_id"].strip() for row in self.rows]
        if any(not image_id for image_id in ids):
            raise ValueError("Annotation CSV contains an empty image_id.")
        if len(ids) != len(set(ids)):
            raise ValueError("Annotation CSV contains duplicate image_id values.")
        for row, image_id in zip(self.rows, ids):
            row["image_id"] = image_id

        self._image_index = self._build_image_index()
        missing_images = sorted(set(ids) - set(self._image_index))
        if missing_images:
            preview = ", ".join(missing_images[:10])
            raise FileNotFoundError(
                f"{len(missing_images)} annotated images are absent from the ZIPs. "
                f"First IDs: {preview}"
            )

    def _build_image_index(self) -> dict[str, tuple[Path, str]]:
        index: dict[str, tuple[Path, str]] = {}
        duplicates: dict[str, list[tuple[Path, str]]] = {}
        for archive_path in self.image_archives:
            if not archive_path.is_file():
                raise FileNotFoundError(f"Image archive not found: {archive_path}")
            with zipfile.ZipFile(archive_path) as archive:
                for name in archive.namelist():
                    member = Path(name)
                    if (
                        name.endswith("/")
                        or member.suffix.lower() not in IMAGE_EXTENSIONS
                        or member.name.startswith("._")
                        or "__MACOSX" in member.parts
                    ):
                        continue
                    image_id = member.stem.strip()
                    if image_id in index:
                        duplicates.setdefault(image_id, [index[image_id]]).append((archive_path, name))
                    else:
                        index[image_id] = (archive_path, name)

        # Accept repeated image IDs only if the files are identical.
        for image_id, references in duplicates.items():
            digests = set()
            for archive_path, member_name in references:
                with zipfile.ZipFile(archive_path) as archive:
                    digests.add(hashlib.sha256(archive.read(member_name)).digest())
            if len(digests) != 1:
                locations = ", ".join(f"{path.name}:{name}" for path, name in references)
                raise ValueError(f"Conflicting image contents for {image_id}: {locations}")
        return index

    def __len__(self) -> int:
        return len(self.rows)

    def _archive(self, path: Path) -> zipfile.ZipFile:
        key = os.fspath(path.resolve())
        archive = self._zip_handles.get(key)
        if archive is None:
            archive = zipfile.ZipFile(path)
            self._zip_handles[key] = archive
        return archive

    def __getitem__(self, index: int) -> GarmentSample:
        row = self.rows[index]
        image_id = row["image_id"]
        archive_path, member_name = self._image_index[image_id]
        image_bytes = self._archive(archive_path).read(member_name)
        with Image.open(io.BytesIO(image_bytes)) as source:
            full_image = source.convert("RGB")

        bbox = tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))
        image = full_image
        if self.crop:
            x1, y1, x2, y2 = bbox
            left = max(0, min(full_image.width, math.floor(x1)))
            top = max(0, min(full_image.height, math.floor(y1)))
            right = max(0, min(full_image.width, math.ceil(x2)))
            bottom = max(0, min(full_image.height, math.ceil(y2)))
            if right <= left or bottom <= top:
                raise ValueError(f"Invalid bbox for image_id={image_id}: {bbox}")
            image = full_image.crop((left, top, right, bottom))
        if self.transform is not None:
            image = self.transform(image)

        return {
            "image": image,
            "image_id": image_id,
            "category": row["df2_class"],
            "bbox_xyxy": bbox,
            "neckline_type": row["neckline_type"].strip() or None,
            "closure_type": row["closure_type"].strip() or None,
            "split": row.get("split") or None,
        }

    def close(self) -> None:
        for archive in self._zip_handles.values():
            archive.close()
        self._zip_handles.clear()

    def __enter__(self) -> "GarmentDataset":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

@torch.inference_mode()
def extract(encoder, processor, archive, csv_path, device, forbidden=None, upper_fractions=(UPPER_FRACTION,), *, split=None):
    features, targets = [], []
    digests = set()
    excluded = 0
    archives = archive if isinstance(archive, (list, tuple)) else [archive]
    with GarmentDataset(csv_path, archives, split=split) as data:
        for start in range(0, len(data), 24):
            crops = []
            for idx in range(start, min(start + 24, len(data))):
                sample = data[idx]
                image = sample["image"]
                archive_path, member = data._image_index[sample["image_id"]]
                digest = hashlib.sha256(data._archive(archive_path).read(member)).digest()
                if forbidden is not None and digest in forbidden:
                    excluded += 1
                    continue
                digests.add(digest)
                crops.append(image)
                neckline = sample["neckline_type"]
                closure = sample["closure_type"]
                targets.append((
                    NECKLINES.index(neckline) if neckline in NECKLINES else -100,
                    CLOSURES.index(closure) if closure in CLOSURES else -100,
                ))
            if not crops:
                continue
            views = list(crops)
            for fraction in upper_fractions:
                views.extend(img.crop((0, 0, img.width, max(1, round(img.height * fraction)))) for img in crops)
            views = [ImageOps.pad(img, (224, 224), color=(120, 115, 110)) for img in views]
            pixels = processor(images=views, return_tensors="pt").pixel_values.to(device)
            embeddings = encoder.get_image_features(pixel_values=pixels)
            if hasattr(embeddings, "pooler_output"):
                embeddings = embeddings.pooler_output
            chunks = F.normalize(embeddings.float(), dim=-1).cpu().split(len(crops))
            features.append(torch.cat(chunks, dim=1))
            if start % 480 == 0:
                print(f"{split or csv_path.stem}: {start}/{len(data)}", flush=True)
    return (torch.cat(features), torch.tensor(targets)), digests, excluded


class AttributeHeads(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.neck = self.head(input_size, len(NECKLINES))
        self.closure = self.head(input_size, len(CLOSURES))

    @staticmethod
    def head(input_size, classes):
        return nn.Sequential(nn.LayerNorm(input_size), nn.Dropout(.20),
                             nn.Linear(input_size, 256), nn.GELU(),
                             nn.Dropout(.25), nn.Linear(256, classes))

    def forward(self, features):
        return self.neck(features), self.closure(features)

class ShapeEncoder:
    def __init__(self, model):
        self.model = model

    def get_image_features(self, pixel_values):
        return self.model(pixel_values=pixel_values).last_hidden_state[:, 0]


def validation_scores(predictions, targets):
    scores = {}
    for column, name in enumerate(("neckline", "closure")):
        expected = targets[:, column]
        mask = expected >= 0
        if not mask.any():
            raise ValueError(f"Validation set has no applicable {name} labels.")
        predicted = predictions[column][mask].argmax(1)
        scores[f"{name}_accuracy"] = predicted.eq(expected[mask]).float().mean().item()
    scores["mean_accuracy"] = (scores["neckline_accuracy"] + scores["closure_accuracy"]) / 2
    return scores


@torch.inference_mode()
def probabilities(model, inputs):
    model.eval()
    return tuple(logits.softmax(1).cpu() for logits in model(inputs))


def copy_weights(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def fit_head(train, validation, device, log_path, *, seed, balance, epochs,
             learning_rate, weight_decay, minimum_lr, smoothing, select_best=False):
    """Fit one head pair and select the reference epoch or average final weights."""
    random.seed(seed)
    torch.manual_seed(seed)
    model = AttributeHeads(train[0].shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=minimum_lr)
    loader = DataLoader(TensorDataset(*train), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    class_weights = []
    for target, size in zip(train[1].T, (len(NECKLINES), len(CLOSURES))):
        counts = target[target >= 0].bincount(minlength=size).float().clamp_min(1)
        class_weights.append((counts.median() / counts).pow(balance).clamp(.5, 2.5).to(device))

    validation_inputs, targets = validation
    last_states = []
    best_score, best_state = -1.0, None
    with log_path.open("a", encoding="utf-8", newline="") as stream:
        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum = 0.0
            epoch_lr = optimizer.param_groups[0]["lr"]
            for features, labels in loader:
                features, labels = features.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                neck_logits, closure_logits = model(features)
                neck_visible = labels[:, 0] >= 0
                closure_visible = labels[:, 1] >= 0
                if select_best:
                    # The original FashionCLIP reference has complete closure labels.
                    loss = F.cross_entropy(closure_logits, labels[:, 1],
                                           weight=class_weights[1], label_smoothing=smoothing)
                else:
                    loss = closure_logits.sum() * 0
                    if closure_visible.any():
                        loss += F.cross_entropy(closure_logits[closure_visible], labels[closure_visible, 1],
                                                weight=class_weights[1], label_smoothing=smoothing)
                if neck_visible.any():
                    loss = loss + F.cross_entropy(neck_logits[neck_visible], labels[neck_visible, 0],
                                                  weight=class_weights[0], label_smoothing=smoothing)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(features)
            scheduler.step()

            scores = validation_scores(probabilities(model, validation_inputs), targets)
            row = {"seed": seed, "epoch": epoch, "train_loss": loss_sum / len(train[1]),
                   "learning_rate": epoch_lr, **scores}
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(f"seed={seed} epoch={epoch}/{epochs} loss={row['train_loss']:.4f} "
                  f"validation_mean={scores['mean_accuracy']:.4f}", flush=True)

            if select_best:
                if scores["mean_accuracy"] > best_score:
                    best_score, best_state = scores["mean_accuracy"], copy_weights(model)
            elif epoch >= epochs - 4:
                last_states.append(copy_weights(model))

    if select_best:
        selected = best_state
    else:
        selected = {name: torch.stack([state[name] for state in last_states]).mean(0)
                    for name in last_states[0]}
    model.load_state_dict(selected)
    return selected, probabilities(model, validation_inputs)


def extract_splits(encoder, processor, data_dir, device):
    archive = data_dir / "images.zip"
    annotations = data_dir / "data.csv"
    if annotations.is_file():
        train, train_hashes, _ = extract(
            encoder, processor, archive, annotations, device, split="train")
        validation, _, excluded = extract(
            encoder, processor, archive, annotations, device, train_hashes, split="validation")
    else:
        train, train_hashes, _ = extract(
            encoder, processor, archive, data_dir / "train_annotations.csv", device)
        validation, _, excluded = extract(
            encoder, processor, archive, data_dir / "validation_annotations.csv", device, train_hashes)
    return train, validation, excluded


def encoder_source(local_path, model_id, revision):
    if local_path is not None:
        return str(local_path), {"local_files_only": True}
    return model_id, {"revision": revision, "local_files_only": True}


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=root / "data/processed/combined_turtleneck_2026-11-30_v3",
                        help="Final dataset directory with data.csv and images.zip.")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--reference-data", type=Path,
                           help="Original combined_dataset directory. Rebuilds the FashionCLIP reference.")
    reference.add_argument("--reference-checkpoint", type=Path,
                           help="Existing project FashionCLIP reference checkpoint.")
    parser.add_argument("--fashion-encoder", type=Path, help="Local snapshot of the pinned FashionCLIP revision.")
    parser.add_argument("--shape-encoder", type=Path, help="Local snapshot of the pinned DINOv2 revision.")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), help="Override automatic device selection.")
    parser.add_argument("--output", type=Path, default=root / "runs/track_b_training",
                        help="New directory for checkpoints and validation logs.")
    args = parser.parse_args()

    reference_data = args.reference_data or root / "data/processed/combined_dataset"
    for data_dir in [args.data, *([] if args.reference_checkpoint else [reference_data])]:
        csv_names = ("data.csv",)
        if data_dir != args.data and not (data_dir / "data.csv").is_file():
            csv_names = ("train_annotations.csv", "validation_annotations.csv")
        for name in (*csv_names, "images.zip"):
            if not (data_dir / name).is_file():
                parser.error(f"Required input missing: {data_dir / name}")
    if args.reference_checkpoint and not args.reference_checkpoint.is_file():
        parser.error(f"Reference checkpoint missing: {args.reference_checkpoint}")
    torch.set_num_threads(6)
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    fashion_source, fashion_options = encoder_source(args.fashion_encoder, FASHION_ENCODER, FASHION_REVISION)
    fashion = CLIPModel.from_pretrained(fashion_source, **fashion_options).to(device).eval()
    fashion_processor = CLIPProcessor.from_pretrained(fashion_source, **fashion_options)

    if args.reference_checkpoint:
        checkpoint = torch.load(args.reference_checkpoint, map_location="cpu", weights_only=True)
        reference_state = checkpoint["member_state_dicts"][0]
    else:
        train, (inputs, labels), _ = extract_splits(fashion, fashion_processor, reference_data, device)
        reference_state, _ = fit_head(
            train, (inputs.to(device), labels), device, output / "reference_epochs.csv",
            seed=4107, balance=.20, epochs=12, learning_rate=.0015, weight_decay=.02,
            minimum_lr=.00008, smoothing=.02, select_best=True,
        )
        del train, inputs, labels

    fashion_train, (fashion_inputs, targets), excluded = extract_splits(
        fashion, fashion_processor, args.data, device)
    del fashion
    reference_model = AttributeHeads(fashion_train[0].shape[1]).to(device)
    reference_model.load_state_dict(reference_state)
    old_neck = probabilities(reference_model, fashion_inputs.to(device))[0]
    del reference_model
    reference_output = output / "fashionclip_reference.pt"
    torch.save({"member_state_dicts": [reference_state], "input_size": fashion_train[0].shape[1]},
               reference_output)

    shape_source, shape_options = encoder_source(args.shape_encoder, SHAPE_ENCODER, SHAPE_REVISION)
    shape = AutoModel.from_pretrained(shape_source, **shape_options).to(device).eval()
    shape_processor = AutoImageProcessor.from_pretrained(shape_source, use_fast=False, **shape_options)
    shape_train, (shape_inputs, shape_targets), shape_excluded = extract_splits(
        ShapeEncoder(shape), shape_processor, args.data, device)
    del shape
    if (excluded != shape_excluded or not torch.equal(fashion_train[1], shape_train[1])
            or not torch.equal(targets, shape_targets)):
        raise RuntimeError("FashionCLIP and DINOv2 splits do not align.")

    train = (torch.cat((fashion_train[0], shape_train[0]), dim=1), fashion_train[1])
    validation_inputs = torch.cat((fashion_inputs, shape_inputs), dim=1).to(device)
    states, member_predictions = [], []
    for seed, balance in MEMBER_SPECS:
        state, predictions = fit_head(
            train, (validation_inputs, targets), device, output / "epoch_metrics.csv",
            seed=seed, balance=balance, epochs=EPOCHS, learning_rate=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY, minimum_lr=MIN_LEARNING_RATE, smoothing=LABEL_SMOOTHING,
        )
        states.append(state)
        member_predictions.append(predictions)

    neck, closure = (torch.stack(scores).mean(0) for scores in zip(*member_predictions))
    scores = validation_scores(((old_neck + neck) / 2, closure), targets)
    torch.save({
        "encoder": FASHION_ENCODER, "encoder_revision": FASHION_REVISION,
        "shape_encoder": SHAPE_ENCODER, "shape_encoder_revision": SHAPE_REVISION,
        "input_size": train[0].shape[1], "upper_fractions": (UPPER_FRACTION,),
        "neckline_labels": NECKLINES, "closure_labels": CLOSURES,
        "member_state_dicts": states, "member_specs": MEMBER_SPECS,
        "previous_checkpoint": os.path.relpath(reference_output, root),
        "head_methods": {"neckline": "blended", "closure": "dual_mean"},
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY, "label_smoothing": LABEL_SMOOTHING,
        "cosine_min_learning_rate": MIN_LEARNING_RATE, "training_rows": len(train[1]),
        "validation_rows": len(targets), "validation_rows_excluded_exact_train_matches": excluded,
        **{f"validation_{name}": value for name, value in scores.items()},
    }, output / "candidate.pt")
    (output / "validation_metrics.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(f"Validation: {scores}\nSaved to {output}", flush=True)


if __name__ == "__main__":
    main()
