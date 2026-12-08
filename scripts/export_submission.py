#!/usr/bin/env python3
"""Create the required Track B JSON from cropped test images and category IDs."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
import math
from contextlib import nullcontext
from zipfile import ZipFile

from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

PROJECT = Path(__file__).resolve().parents[1]
NECKLINES = [
    "round", "v_neck", "scoop", "square", "boat", "sweetheart", "halter",
    "one_shoulder", "off_shoulder", "turtleneck", "cowl", "asymmetric",
    "u_neck", "high", "sling",
]
CLOSURES = ["zipper", "button", "pullover", "tie", "snap", "hook", "tie belt"]


def device_for_training():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class AttributeHeads(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.neck = self._head(input_size, len(NECKLINES))
        self.closure = self._head(input_size, len(CLOSURES))

    @staticmethod
    def _head(input_size, classes):
        return nn.Sequential(
            nn.LayerNorm(input_size), nn.Dropout(0.20),
            nn.Linear(input_size, 256), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(256, classes),
        )


class ShapeEncoder:
    def __init__(self, model):
        self.model = model

    def get_image_features(self, pixel_values):
        return self.model(pixel_values=pixel_values).last_hidden_state[:, 0]

CHECKPOINT = PROJECT / "models/experiments/high_neck_refit_2026-11-30/candidate.pt"
NO_NECKLINE_CATEGORIES = {7, 8, 9}
BATCH_SIZE = 24
CATEGORY_NAMES = (
    "short sleeve top", "long sleeve top", "short sleeve outwear",
    "long sleeve outwear", "vest", "sling", "shorts", "trousers", "skirt",
    "short sleeve dress", "long sleeve dress", "vest dress", "sling dress",
)
BOX_FIELDS = ("x1", "y1", "x2", "y2")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class SubmissionPredictor:
    def __init__(self, checkpoint: Path = CHECKPOINT):
        self.device = device_for_training()
        self.config = torch.load(checkpoint, map_location="cpu", weights_only=True)
        previous = torch.load(PROJECT / self.config["previous_checkpoint"],
                              map_location="cpu", weights_only=True)
        self.old_heads = self._load_heads(previous)
        self.new_heads = self._load_heads(self.config)

        cache = Path.home() / ".cache/huggingface/hub"
        fashion_dir = cache / ("models--" + self.config["encoder"].replace("/", "--")) / "snapshots" / self.config["encoder_revision"]
        shape_dir = cache / ("models--" + self.config["shape_encoder"].replace("/", "--")) / "snapshots" / self.config["shape_encoder_revision"]
        self.fashion = CLIPModel.from_pretrained(fashion_dir, local_files_only=True).to(self.device).eval()
        self.fashion_processor = CLIPProcessor.from_pretrained(fashion_dir, local_files_only=True)
        shape_model = AutoModel.from_pretrained(shape_dir, local_files_only=True).to(self.device).eval()
        self.shape = ShapeEncoder(shape_model)
        self.shape_processor = AutoImageProcessor.from_pretrained(shape_dir, local_files_only=True, use_fast=False)

    def _load_heads(self, config):
        members = []
        for state in config["member_state_dicts"]:
            head = AttributeHeads(config["input_size"]).to(self.device).eval()
            head.load_state_dict(state)
            members.append(head)
        return members

    @torch.inference_mode()
    def _features(self, encoder, processor, images):
        views = []
        for image in images:
            views.append(image)
            for fraction in self.config["upper_fractions"]:
                views.append(image.crop((0, 0, image.width, max(1, round(image.height * fraction)))))
        views = [ImageOps.pad(image, (224, 224), color=(120, 115, 110)) for image in views]
        pixels = processor(images=views, return_tensors="pt").pixel_values.to(self.device)
        features = encoder.get_image_features(pixel_values=pixels)
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        features = F.normalize(features.float(), dim=-1)
        return features.reshape(len(images), -1)

    @torch.inference_mode()
    def predict_batch(self, images):
        fashion = self._features(self.fashion, self.fashion_processor, images)
        shape = self._features(self.shape, self.shape_processor, images)
        dual = torch.cat((fashion, shape), dim=1)

        old_neck = self.old_heads[0].neck(fashion).softmax(1)
        new_neck = torch.stack([head.neck(dual).softmax(1) for head in self.new_heads]).mean(0)
        new_closure = torch.stack([head.closure(dual).softmax(1) for head in self.new_heads]).mean(0)

        neck_method = self.config.get("head_methods", {}).get("neckline", "blended")
        closure_method = self.config.get("head_methods", {}).get("closure", "dual_mean")
        if neck_method == "blended":
            neck_scores = (old_neck + new_neck) / 2
        elif neck_method == "current":
            neck_scores = old_neck
        elif neck_method == "dual_mean":
            neck_scores = new_neck
        else:
            raise ValueError(f"Unsupported neckline route in checkpoint: {neck_method}")
        if closure_method == "dual_mean":
            closure_scores = new_closure
        elif closure_method == "current":
            old_closure = torch.stack([head.closure(fashion).softmax(1) for head in self.old_heads]).mean(0)
            closure_scores = old_closure
        elif closure_method == "blended":
            old_closure = torch.stack([head.closure(fashion).softmax(1) for head in self.old_heads]).mean(0)
            closure_scores = (old_closure + new_closure) / 2
        else:
            raise ValueError(f"Unsupported closure route in checkpoint: {closure_method}")

        neck_ids = neck_scores.argmax(1).tolist()
        closure_ids = closure_scores.argmax(1).tolist()
        return [
            (self.config["neckline_labels"][neck], self.config["closure_labels"][closure])
            for neck, closure in zip(neck_ids, closure_ids)
        ]


def read_metadata(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        sample = source.read(4096)
        source.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample.splitlines()[0], delimiters=",;\t")
        except (csv.Error, IndexError):
            dialect = "excel"
        reader = csv.DictReader(source, dialect=dialect)
        if reader.fieldnames:
            reader.fieldnames = [
                re.sub(r"[ _-]+", "", name.strip().lower()) for name in reader.fieldnames
            ]
        fields = set(reader.fieldnames or ())
        category_column = next((name for name in ("categoryid", "type", "df2class", "category")
                                if name in fields), None)
        if "imageid" not in fields or category_column is None:
            raise ValueError("CSV must include image_id and a category column (type or category_id).")
        if fields.intersection(BOX_FIELDS) and not set(BOX_FIELDS).issubset(fields):
            raise ValueError("Provide all four crop columns: x1, y1, x2, y2.")
        rows = list(reader)
    if not rows:
        raise ValueError("Metadata CSV contains no rows.")
    ids, result = set(), []
    for line, row in enumerate(rows, start=2):
        image_id = (row["imageid"] or "").strip()
        if not image_id or Path(image_id).name != image_id or image_id in {".", ".."}:
            raise ValueError(f"Invalid image_id on metadata row {line}: {image_id!r}")
        if image_id in ids:
            raise ValueError(f"Duplicate image_id in metadata: {image_id}")
        ids.add(image_id)
        try:
            category = (row[category_column] or "").strip()
            if category.isdecimal():
                category_id = int(category)
            else:
                category_id = CATEGORY_NAMES.index(re.sub(r"[_-]+", " ", category.lower())) + 1
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid category_id on metadata row {line}: {row[category_column]!r}") from exc
        if category_id not in range(1, 14):
            raise ValueError(f"category_id must be from 1 to 13, got {category_id} on row {line}")
        coords = [(row.get(name) or "").strip() for name in BOX_FIELDS]
        box = None
        if set(BOX_FIELDS).issubset(fields):
            try:
                box = tuple(float(value) for value in coords)
                if not all(math.isfinite(value) for value in box) or box[0] >= box[2] or box[1] >= box[3]:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"Invalid crop coordinates on CSV row {line}: {coords}") from exc
        result.append({"image_id": image_id, "category_id": category_id, "box": box})
    return result


def resolve_images(files, rows):
    index = {}
    for file in files:
        name = Path(file)
        if name.suffix.lower() in IMAGE_SUFFIXES and not name.name.startswith("._"):
            for key in {name.name, name.stem}:
                index.setdefault(key, []).append(file)
    paths = []
    for row in rows:
        image_id = row["image_id"]
        matches = index.get(image_id) or index.get(Path(image_id).stem, [])
        if len(matches) != 1:
            raise ValueError(f"Expected one image for {image_id!r}, found {len(matches)}.")
        paths.append(matches[0])
    return paths


def load_batch(paths, rows, archive, already_cropped):
    images = []
    for path, row in zip(paths, rows):
        source = archive.open(path) if archive else Path(path).open("rb")
        with source, Image.open(source) as original:
            box = row["box"]
            if box is not None and not already_cropped:
                # The CSV coordinates refer to the original pixel grid.
                left = max(0, math.floor(box[0]))
                top = max(0, math.floor(box[1]))
                right = min(original.width, math.ceil(box[2]))
                bottom = min(original.height, math.ceil(box[3]))
                if left >= right or top >= bottom:
                    raise ValueError(f"Crop falls outside the image: {row['image_id']}")
                images.append(original.crop((left, top, right, bottom)).convert("RGB"))
            else:
                images.append(ImageOps.exif_transpose(original).convert("RGB"))
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="CSV with image_id, category_id or type, and optional x1,y1,x2,y2")
    parser.add_argument("--images", type=Path, required=True, help="Test image directory or ZIP archive")
    parser.add_argument("--group", default="G10", help="Group identifier for legacy output")
    parser.add_argument("--legacy-format", action="store_true")
    parser.add_argument("--already-cropped", action="store_true", help="Ignore crop coordinates for pre-cropped images")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON path")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    if not re.fullmatch(r"G\d{2}", args.group):
        parser.error("--group must be formatted like G08")
    if not args.images.is_dir() and not args.images.is_file():
        parser.error(f"Images directory or ZIP not found: {args.images}")
    rows = read_metadata(args.metadata)
    torch.set_num_threads(6)
    predictions = []
    with (ZipFile(args.images) if args.images.is_file() else nullcontext()) as archive:
        files = archive.namelist() if archive else (p for p in args.images.rglob("*") if p.is_file())
        image_paths = resolve_images(files, rows)
        predictor = SubmissionPredictor(args.checkpoint)
        neck_key, closure_key = ("neckline_type", "closure_type") if args.legacy_format else ("neckline", "closure")
        for start in range(0, len(rows), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(rows))
            batch = rows[start:end]
            images = load_batch(image_paths[start:end], batch, archive, args.already_cropped)
            labels = predictor.predict_batch(images)
            for row, (neckline, closure) in zip(batch, labels):
                attributes = {}
                if row["category_id"] not in NO_NECKLINE_CATEGORIES:
                    attributes[neck_key] = neckline
                attributes[closure_key] = closure
                predictions.append({
                    "image_id": row["image_id"],
                    "category_id": row["category_id"],
                    "attributes": attributes,
                })
            print(f"Predicted {end}/{len(rows)}", flush=True)

    submission = {"group_id": args.group, "track": "B", "predictions": predictions} if args.legacy_format else predictions
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(submission, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Wrote {len(predictions)} predictions to {args.output}", flush=True)


if __name__ == "__main__":
    main()
