# -*- coding: utf-8 -*-
"""
SAM 2 sanity check: run the automatic mask generator on labeled carbonate images and
measure how well its class-agnostic regions line up with the ground-truth masks.

What it does per image:
  1. Runs SAM2AutomaticMaskGenerator on the image (optionally rescaled by --scale) in its
     multi-crop mode: one whole-image pass plus zoomed crops (--tiling amg, default).
     Catch-all matrix masks larger than --max_region_frac of the image are dropped.
  2. Caches the merged regions to <out_dir>/regions/<stem>.npz so later stages
     (DINO fusion, region classifier) can reuse them without re-running SAM 2.
  3. Compares regions to the GT mask:
       - coverage:     fraction of each class's pixels that fall inside any SAM region
       - purity:       how much of each region is a single GT class
       - oracle IoU:   per-class IoU if every region were given its majority GT class
                       (an upper bound for "SAM regions + perfect classifier")
       - grain recall: fraction of GT grain components matched by a SAM mask at IoU>=0.5/0.75
  4. Saves overview + zoomed comparison panels and a per-class summary CSV.

Example (local, Apple Silicon):
    python code/model_training_pipeline/sam2_generate_masks.py \
      --checkpoint checkpoints/sam2.1_hiera_large.pt \
      --images "00_TK-0.3.jpg" "12_TK-109.0.jpg" --scale 0.5
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

# Label ids 0–17, matching swin_training_pipeline_221.py.
CLASS_NAMES = (
    "background",
    "bivalves",
    "micrite",
    "cement",
    "echinoderms",
    "foraminifera",
    "calcareous algae",
    "peloid",
    "unid biota",
    "ooid",
    "gastropods",
    "scale bar",
    "mollusk",
    "ostracod",
    "aggregate grain",
    "brachiopod",
    "sponge",
    "watermark",
)
NUM_CLASSES = len(CLASS_NAMES)
IGNORE_INDEX = 255
# Scale bar, watermark, and ids >= NUM_CLASSES (remapped to IGNORE_INDEX in load_pair, as the
# training pipeline does).
IGNORE_IDS = (11, 17, IGNORE_INDEX)
MATRIX_IDS = (0, 2, 3)  # background, micrite, cement: continuous "stuff", not discrete grains
GRAIN_IDS = tuple(c for c in range(NUM_CLASSES) if c not in IGNORE_IDS + MATRIX_IDS)
UNASSIGNED = 255

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMG_DIR = REPO_ROOT / "data/carbonate_imgs_and_masks/my_dataset/img"
DEFAULT_MASK_DIR = REPO_ROOT / "data/carbonate_imgs_and_masks/my_dataset/masks_machine"

MODEL_CFGS = {
    "large": "configs/sam2.1/sam2.1_hiera_l.yaml",
    "base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--img_dir", type=Path, default=DEFAULT_IMG_DIR)
    p.add_argument("--mask_dir", type=Path, default=DEFAULT_MASK_DIR)
    p.add_argument("--images", nargs="*", default=None,
                   help="Image filenames to process. Default: --n_images files evenly spaced through the folder.")
    p.add_argument("--n_images", type=int, default=4)
    p.add_argument("--model", choices=sorted(MODEL_CFGS), default="large")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to the matching sam2.1_*.pt file.")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--scale", type=float, default=1.0,
                   help="Rescale images before tiling (0.5 = half resolution, 4x fewer tiles). Images are "
                   "never shrunk so their short side drops below --tile.")
    p.add_argument("--tiling", choices=["amg", "manual"], default="amg",
                   help="amg: SAM 2's built-in multi-crop mode (one whole-image pass, so large objects "
                   "are seen whole, plus zoomed crops for small grains; crop-edge masks are discarded "
                   "and duplicates merged by SAM 2). manual: this script's fixed 1024 tiles, which "
                   "cannot see objects larger than --overlap whole.")
    p.add_argument("--crop_n_layers", type=int, default=1,
                   help="amg tiling: 1 = whole image + 2x2 crops; 2 = also 4x4 crops (for full-res images).")
    p.add_argument("--crop_overlap_ratio", type=float, default=512 / 1500)
    p.add_argument("--tile", type=int, default=1024)
    p.add_argument("--overlap", type=int, default=256)
    # SAM2AutomaticMaskGenerator settings.
    p.add_argument("--points_per_side", type=int, default=32)
    p.add_argument("--points_per_batch", type=int, default=64)
    p.add_argument("--pred_iou_thresh", type=float, default=0.8)
    p.add_argument("--stability_score_thresh", type=float, default=0.92)
    p.add_argument("--box_nms_thresh", type=float, default=0.7)
    p.add_argument("--min_mask_region_area", type=int, default=100,
                   help="Remove small holes/islands (pixels, at the processed scale).")
    p.add_argument("--use_m2m", action="store_true", help="Refine masks with one extra mask-to-mask pass.")
    # Merge / analysis.
    p.add_argument("--max_region_frac", type=float, default=0.4,
                   help="Drop masks covering more than this fraction of their tile (SAM 2's catch-all "
                   "matrix masks). Set to 1.0 to keep everything.")
    p.add_argument("--keep_truncated", action="store_true",
                   help="Keep masks cut off by an internal tile edge (only useful for grains larger "
                   "than --overlap). Default: drop them, since they leave straight seams.")
    p.add_argument("--dedup_iou", type=float, default=0.6,
                   help="Drop a mask if it overlaps a kept mask from another tile at this IoU.")
    p.add_argument("--min_grain_area", type=int, default=200,
                   help="Ignore GT grain components smaller than this (pixels, at the processed scale).")
    p.add_argument("--out_dir", type=Path, default=REPO_ROOT / "sam2_sanity_check")
    p.add_argument("--analyze_only", action="store_true",
                   help="Skip SAM 2 and re-run the analysis/plots from cached regions.")
    return p.parse_args()


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_generator(args: argparse.Namespace, device: torch.device):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    model = build_sam2(MODEL_CFGS[args.model], str(args.checkpoint), device=device, apply_postprocessing=False)
    return SAM2AutomaticMaskGenerator(
        model,
        points_per_side=args.points_per_side,
        points_per_batch=args.points_per_batch,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        box_nms_thresh=args.box_nms_thresh,
        min_mask_region_area=args.min_mask_region_area,
        use_m2m=args.use_m2m,
        crop_n_layers=args.crop_n_layers if args.tiling == "amg" else 0,
        crop_overlap_ratio=args.crop_overlap_ratio,
        crop_nms_thresh=args.box_nms_thresh,
        output_mode="binary_mask",
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_pair(img_path: Path, mask_dir: Path, scale: float, min_side: int) -> tuple[np.ndarray, np.ndarray]:
    """Load an image/mask pair, rescaled by `scale` but never shrunk so its short side drops
    below `min_side` (one tile): small images are processed at native resolution."""
    img = Image.open(img_path).convert("RGB")
    gt = Image.open(mask_dir / f"{img_path.stem}.png")
    if gt.size != img.size:
        raise SystemExit(f"{img_path.name}: image {img.size} and mask {gt.size} differ.")
    native = img.size
    if scale < 1.0:
        scale = min(1.0, max(scale, min_side / min(native)))
    if scale != 1.0:
        size = (round(img.width * scale), round(img.height * scale))
        img = img.resize(size, Image.Resampling.LANCZOS)
        gt = gt.resize(size, Image.Resampling.NEAREST)
    print(f"    native size {native[0]}x{native[1]}, processed at scale {scale:.2f}")
    gt = np.array(gt).astype(np.uint8)
    oob = (gt >= NUM_CLASSES) & (gt != IGNORE_INDEX)
    if oob.any():
        ids, counts = np.unique(gt[oob], return_counts=True)
        print(f"    WARNING: label ids {ids.tolist()} are outside 0–{NUM_CLASSES - 1} "
              f"({oob.mean():.1%} of pixels); treating them as ignore.")
        gt[oob] = IGNORE_INDEX
    return np.array(img), gt


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, stride))
    starts.append(length - tile)
    return sorted(set(starts))


# ---------------------------------------------------------------------------
# Region generation + cross-tile merge
# ---------------------------------------------------------------------------


def tight_crop(seg: np.ndarray) -> tuple[int, int, int, int, np.ndarray] | None:
    rows = np.flatnonzero(seg.any(axis=1))
    cols = np.flatnonzero(seg.any(axis=0))
    if rows.size == 0:
        return None
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return int(x0), int(y0), int(x1), int(y1), seg[y0:y1, x0:x1].copy()


def generate_regions(img: np.ndarray, generator, args: argparse.Namespace) -> list[dict]:
    if args.tiling == "amg":
        return generate_regions_amg(img, generator, args)
    H, W = img.shape[:2]
    stride = args.tile - args.overlap
    candidates: list[dict] = []
    ys, xs = tile_starts(H, args.tile, stride), tile_starts(W, args.tile, stride)
    n_tiles = len(ys) * len(xs)
    t_all = time.time()
    for ti, (ty, tx) in enumerate([(y, x) for y in ys for x in xs]):
        t0 = time.time()
        sub = np.ascontiguousarray(img[ty:ty + args.tile, tx:tx + args.tile])
        th, tw = sub.shape[:2]
        on_cuda = next(generator.predictor.model.parameters()).device.type == "cuda"
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_cuda):
            masks = generator.generate(sub)
        n_large = n_trunc = 0
        for m in masks:
            # SAM 2 tends to return one "everything else" mask per tile covering the matrix
            # (micrite + cement + background). It's clipped to the tile, so it produces
            # rectangular seams after merging, and it isn't a grain. Leave the matrix unassigned.
            if m["area"] > args.max_region_frac * th * tw:
                n_large += 1
                continue
            crop = tight_crop(m["segmentation"])
            if crop is None:
                continue
            x0, y0, x1, y1, bits = crop
            truncated = (
                (x0 == 0 and tx > 0) or (y0 == 0 and ty > 0)
                or (x1 == tw and tx + tw < W) or (y1 == th and ty + th < H)
            )
            # A mask cut by an internal tile edge is either a grain that a neighboring tile
            # sees whole (overlap >= grain size) or a band of matrix; both are better dropped
            # than kept with a straight edge.
            if truncated and not args.keep_truncated:
                n_trunc += 1
                continue
            candidates.append({
                "box": (x0 + tx, y0 + ty, x1 + tx, y1 + ty),
                "bits": bits,
                "area": int(bits.sum()),
                "score": float(m["predicted_iou"] * m["stability_score"]),
                "truncated": bool(truncated),
                "tile": ti,
            })
        print(f"    tile {ti + 1}/{n_tiles} at ({tx},{ty}): {len(masks)} masks "
              f"({n_large} dropped as > {args.max_region_frac:.0%} of tile, {n_trunc} cut by tile edge), "
              f"{time.time() - t0:.1f}s")
    print(f"    {len(candidates)} raw masks from {n_tiles} tiles in {time.time() - t_all:.0f}s")
    return merge_across_tiles(candidates, args.dedup_iou)


def generate_regions_amg(img: np.ndarray, generator, args: argparse.Namespace) -> list[dict]:
    """One call on the whole image; SAM 2 handles the crops, crop-edge masks and cross-crop NMS."""
    H, W = img.shape[:2]
    t0 = time.time()
    on_cuda = next(generator.predictor.model.parameters()).device.type == "cuda"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_cuda):
        masks = generator.generate(np.ascontiguousarray(img))
    regions, n_large = [], 0
    for m in masks:
        # The whole-image pass returns catch-all matrix masks (micrite + cement + background).
        if m["area"] > args.max_region_frac * H * W:
            n_large += 1
            continue
        crop = tight_crop(m["segmentation"])
        if crop is None:
            continue
        x0, y0, x1, y1, bits = crop
        regions.append({
            "box": (x0, y0, x1, y1),
            "bits": bits,
            "area": int(bits.sum()),
            "score": float(m["predicted_iou"] * m["stability_score"]),
            "truncated": False,
            "tile": 0,
        })
    n_crops = sum(4 ** i for i in range(args.crop_n_layers + 1))
    print(f"    {len(masks)} masks from 1 whole-image pass + {n_crops - 1} crops "
          f"({n_large} dropped as > {args.max_region_frac:.0%} of image), {time.time() - t0:.0f}s")
    return regions


def box_overlap(a: tuple, b: tuple) -> tuple[int, int, int, int] | None:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def intersection(a: dict, b: dict) -> int:
    ov = box_overlap(a["box"], b["box"])
    if ov is None:
        return 0
    x0, y0, x1, y1 = ov
    pa = a["bits"][y0 - a["box"][1]:y1 - a["box"][1], x0 - a["box"][0]:x1 - a["box"][0]]
    pb = b["bits"][y0 - b["box"][1]:y1 - b["box"][1], x0 - b["box"][0]:x1 - b["box"][0]]
    return int(np.logical_and(pa, pb).sum())


def merge_across_tiles(cands: list[dict], dedup_iou: float) -> list[dict]:
    """Greedy cross-tile dedup. Complete masks are kept first (highest score first); a
    truncated mask is kept only if no kept mask already covers half of it."""
    order = sorted(cands, key=lambda m: (m["truncated"], -m["score"]))
    kept: list[dict] = []
    boxes = np.zeros((0, 4), dtype=np.int64)
    tiles = np.zeros((0,), dtype=np.int64)
    for c in order:
        if len(kept):
            b = c["box"]
            hit = (
                (boxes[:, 0] < b[2]) & (boxes[:, 2] > b[0]) & (boxes[:, 1] < b[3]) & (boxes[:, 3] > b[1])
                & (tiles != c["tile"])
            )
            dup = False
            for k in np.flatnonzero(hit):
                inter = intersection(c, kept[k])
                if c["truncated"]:
                    dup = inter / c["area"] >= 0.5
                else:
                    dup = inter / (c["area"] + kept[k]["area"] - inter) >= dedup_iou
                if dup:
                    break
            if dup:
                continue
        kept.append(c)
        boxes = np.vstack([boxes, np.array(c["box"])[None]])
        tiles = np.append(tiles, c["tile"])
    return kept


def save_regions(path: Path, regions: list[dict], shape: tuple[int, int]) -> None:
    np.savez_compressed(
        path,
        shape=np.array(shape),
        boxes=np.array([r["box"] for r in regions], dtype=np.int32).reshape(-1, 4),
        scores=np.array([r["score"] for r in regions], dtype=np.float32),
        truncated=np.array([r["truncated"] for r in regions], dtype=bool),
        tiles=np.array([r["tile"] for r in regions], dtype=np.int32),
        bits=np.array([np.packbits(r["bits"], axis=None) for r in regions] + [None], dtype=object)[:-1],
    )


def load_regions(path: Path) -> tuple[list[dict], tuple[int, int]]:
    z = np.load(path, allow_pickle=True)
    regions = []
    for box, score, trunc, tile, packed in zip(z["boxes"], z["scores"], z["truncated"], z["tiles"], z["bits"]):
        x0, y0, x1, y1 = (int(v) for v in box)
        bits = np.unpackbits(packed, count=(y1 - y0) * (x1 - x0)).reshape(y1 - y0, x1 - x0).astype(bool)
        regions.append({"box": (x0, y0, x1, y1), "bits": bits, "area": int(bits.sum()),
                        "score": float(score), "truncated": bool(trunc), "tile": int(tile)})
    return regions, tuple(int(v) for v in z["shape"])


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def partition_map(regions: list[dict], shape: tuple[int, int]) -> np.ndarray:
    """Paint regions largest-first so smaller (usually more specific) masks end up on top."""
    rmap = np.full(shape, -1, dtype=np.int32)
    for i in sorted(range(len(regions)), key=lambda i: -regions[i]["area"]):
        x0, y0, x1, y1 = regions[i]["box"]
        rmap[y0:y1, x0:x1][regions[i]["bits"]] = i
    return rmap


def oracle_labels(rmap: np.ndarray, gt: np.ndarray, n_regions: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Give each visible region its majority GT class. Returns (oracle map, region class, region purity)."""
    valid = (rmap >= 0) & ~np.isin(gt, IGNORE_IDS)
    hist = np.zeros((n_regions, NUM_CLASSES), dtype=np.int64)
    np.add.at(hist, (rmap[valid], gt[valid]), 1)
    totals = hist.sum(axis=1)
    region_cls = hist.argmax(axis=1)
    purity = np.where(totals > 0, hist.max(axis=1) / np.maximum(totals, 1), np.nan)
    lut = np.append(np.where(totals > 0, region_cls, UNASSIGNED), UNASSIGNED).astype(np.uint8)
    return lut[rmap], region_cls, purity  # rmap == -1 indexes the trailing UNASSIGNED entry


def grain_matches(regions: list[dict], gt: np.ndarray, min_area: int) -> list[tuple[int, float]]:
    """For each GT grain component, the best IoU achieved by any single SAM region."""
    boxes = np.array([r["box"] for r in regions]).reshape(-1, 4)
    out = []
    for cls in GRAIN_IDS:
        n, lab, stats, _ = cv2.connectedComponentsWithStats((gt == cls).astype(np.uint8), connectivity=8)
        for j in range(1, n):
            x, y, w, h, area = stats[j]
            if area < min_area:
                continue
            comp = {"box": (x, y, x + w, y + h), "bits": lab[y:y + h, x:x + w] == j, "area": int(area)}
            hit = (boxes[:, 0] < x + w) & (boxes[:, 2] > x) & (boxes[:, 1] < y + h) & (boxes[:, 3] > y)
            best = 0.0
            for k in np.flatnonzero(hit):
                inter = intersection(comp, regions[k])
                if inter:
                    best = max(best, inter / (area + regions[k]["area"] - inter))
            out.append((cls, best))
    return out


def per_class_stats(gt: np.ndarray, rmap: np.ndarray, oracle: np.ndarray) -> dict[str, np.ndarray]:
    valid = ~np.isin(gt, IGNORE_IDS)
    gt_px = np.bincount(gt[valid], minlength=NUM_CLASSES)[:NUM_CLASSES]
    covered = np.bincount(gt[valid & (rmap >= 0)], minlength=NUM_CLASSES)[:NUM_CLASSES]
    inter = np.bincount(gt[valid & (oracle == gt)], minlength=NUM_CLASSES)[:NUM_CLASSES]
    pred_px = np.bincount(oracle[valid & (oracle != UNASSIGNED)], minlength=NUM_CLASSES)[:NUM_CLASSES]
    return {"gt_px": gt_px, "covered": covered, "inter": inter, "union": gt_px + pred_px - inter}


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

_PALETTE = (np.array(plt.get_cmap("tab20").colors) * 255).astype(np.uint8)


def colorize(labels: np.ndarray) -> np.ndarray:
    out = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for c in range(NUM_CLASSES):
        out[labels == c] = _PALETTE[c % len(_PALETTE)]
    return out  # UNASSIGNED stays black


def region_overlay(img: np.ndarray, rmap: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    colors = rng.integers(40, 256, size=(rmap.max() + 2, 3), dtype=np.uint8)
    colors[-1] = 0
    fill = colors[rmap]  # -1 -> last color (black)
    out = (0.55 * img + 0.45 * fill).astype(np.uint8)
    out[rmap < 0] = (0.35 * img[rmap < 0]).astype(np.uint8)
    out[_boundaries(rmap)] = 255
    return out


def _boundaries(rmap: np.ndarray) -> np.ndarray:
    b = np.zeros(rmap.shape, dtype=bool)
    b[:, 1:] |= rmap[:, 1:] != rmap[:, :-1]
    b[1:, :] |= rmap[1:, :] != rmap[:-1, :]
    return b


def legend_handles(labels: list[np.ndarray]):
    from matplotlib.patches import Patch

    present = sorted(set(np.concatenate([np.unique(l) for l in labels]).tolist()) - {UNASSIGNED})
    handles = [Patch(color=_PALETTE[c % len(_PALETTE)] / 255, label=CLASS_NAMES[c]) for c in present]
    handles.append(Patch(color="black", label="unassigned"))
    return handles


def save_panels(stem: str, img, gt, rmap, oracle, out_dir: Path) -> None:
    oracle = np.where(np.isin(gt, IGNORE_IDS), gt, oracle)  # show ignored classes as GT, not "unassigned"

    def show_row(axes, sl, title_suffix=""):
        panels = [
            (img[sl], "Original"),
            (colorize(gt[sl]), "Ground truth"),
            (region_overlay(img[sl], rmap[sl]), "SAM 2 regions"),
            (colorize(oracle[sl]), "Oracle (region = majority GT class)"),
        ]
        for ax, (im, title) in zip(axes, panels):
            ax.imshow(im, interpolation="nearest")
            ax.set_title(title + title_suffix, fontsize=10)
            ax.axis("off")

    fig, axes = plt.subplots(1, 4, figsize=(22, 5.5 * gt.shape[0] / gt.shape[1] + 1.2))
    show_row(axes, np.s_[:, :])
    fig.legend(handles=legend_handles([gt, oracle]), loc="lower center", ncol=10, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(stem, fontsize=12)
    fig.savefig(out_dir / f"{stem}_overview.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Two zoomed windows: the one richest in grain pixels and the one richest in micrite/cement.
    H, W = gt.shape
    win = min(768, H, W)
    best = {}
    for name, ids in (("grains", GRAIN_IDS), ("matrix", (2, 3))):
        frac = cv2.boxFilter(np.isin(gt, ids).astype(np.float32), -1, (win, win), normalize=True)
        frac = frac[win // 2:H - win // 2 + 1, win // 2:W - win // 2 + 1]
        y, x = np.unravel_index(np.argmax(frac), frac.shape)
        best[name] = np.s_[y:y + win, x:x + win]
    fig, axes = plt.subplots(2, 4, figsize=(22, 11.5))
    for row, (name, sl) in zip(axes, best.items()):
        show_row(row, sl, f" — {name} zoom")
    fig.savefig(out_dir / f"{stem}_zoom.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    (out_dir / "regions").mkdir(parents=True, exist_ok=True)
    (out_dir / "panels").mkdir(parents=True, exist_ok=True)

    available = sorted(
        p for p in args.img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"} and (args.mask_dir / f"{p.stem}.png").exists()
    )
    print(f"{len(available)} images in {args.img_dir} have a matching mask in {args.mask_dir}")
    if args.images:
        paths = [args.img_dir / n for n in args.images]
        missing = [p.name for p in paths if p not in available]
        if missing:
            raise SystemExit(f"Not found (or no matching mask): {missing}\nFirst few available: {[p.name for p in available[:10]]}")
    else:
        # Evenly spaced across the sorted list, so the sample spans different sections/sources.
        idx = np.unique(np.linspace(0, len(available) - 1, min(args.n_images, len(available))).round().astype(int))
        paths = [available[i] for i in idx]
    print("Processing:", [p.name for p in paths])
    generator = None
    if not args.analyze_only:
        device = pick_device(args.device)
        print(f"Loading SAM 2 ({args.model}) on {device} ...")
        generator = build_generator(args, device)

    totals = {k: np.zeros(NUM_CLASSES, dtype=np.int64) for k in ("gt_px", "covered", "inter", "union")}
    matches: list[tuple[int, float]] = []
    purities: list[np.ndarray] = []
    region_classes: list[np.ndarray] = []
    per_image = []
    for path in paths:
        print(f"\n{path.name}")
        img, gt = load_pair(path, args.mask_dir, args.scale, args.tile)
        cache = out_dir / "regions" / f"{path.stem}.npz"
        if args.analyze_only:
            regions, shape = load_regions(cache)
            if shape != gt.shape:
                raise SystemExit(f"{cache} was made at a different --scale.")
        else:
            regions = generate_regions(img, generator, args)
            save_regions(cache, regions, gt.shape)

        rmap = partition_map(regions, gt.shape)
        oracle, rcls, purity = oracle_labels(rmap, gt, len(regions))
        stats = per_class_stats(gt, rmap, oracle)
        for k in totals:
            totals[k] += stats[k]
        img_matches = grain_matches(regions, gt, args.min_grain_area)
        matches += img_matches
        visible = ~np.isnan(purity)
        purities.append(purity[visible])
        region_classes.append(rcls[visible])
        valid = ~np.isin(gt, IGNORE_IDS)
        summary = {
            "image": path.name,
            "size": list(gt.shape),
            "regions": len(regions),
            "truncated": int(sum(r["truncated"] for r in regions)),
            "coverage": float((rmap[valid] >= 0).mean()),
            "mean_purity": float(np.nanmean(purity)) if visible.any() else None,
            "grain_recall@0.5": float(np.mean([m >= 0.5 for _, m in img_matches])) if img_matches else None,
        }
        per_image.append(summary)
        print("    " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in summary.items() if k != "image"))
        save_panels(path.stem, img, gt, rmap, oracle, out_dir / "panels")

    # Per-class summary across all processed images.
    purities_all = np.concatenate(purities) if purities else np.array([])
    rcls_all = np.concatenate(region_classes) if region_classes else np.array([], dtype=int)
    best_iou = np.array([m for _, m in matches])
    match_cls = np.array([c for c, _ in matches], dtype=int)
    rows = []
    for c in range(NUM_CLASSES):
        if c in IGNORE_IDS or totals["gt_px"][c] == 0:
            continue
        sel = match_cls == c
        rsel = rcls_all == c
        rows.append({
            "class": CLASS_NAMES[c],
            "type": "matrix" if c in MATRIX_IDS else "grain",
            "gt_pixels": int(totals["gt_px"][c]),
            "coverage": totals["covered"][c] / totals["gt_px"][c],
            "oracle_iou": totals["inter"][c] / max(totals["union"][c], 1),
            "n_regions": int(rsel.sum()),
            "mean_region_purity": float(purities_all[rsel].mean()) if rsel.any() else float("nan"),
            "gt_grains": int(sel.sum()),
            "grain_recall@0.5": float((best_iou[sel] >= 0.5).mean()) if sel.any() else float("nan"),
            "grain_recall@0.75": float((best_iou[sel] >= 0.75).mean()) if sel.any() else float("nan"),
            "mean_best_iou": float(best_iou[sel].mean()) if sel.any() else float("nan"),
        })

    with open(out_dir / "per_class_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "per_image_summary.json", "w") as f:
        json.dump({"args": {k: str(v) for k, v in vars(args).items()}, "images": per_image}, f, indent=2)

    print(f"\n{'class':<18}{'type':<8}{'cover':>7}{'oracle':>8}{'regions':>9}{'purity':>8}{'grains':>8}{'R@.5':>7}{'R@.75':>7}")
    for r in rows:
        print(f"{r['class']:<18}{r['type']:<8}{r['coverage']:>7.2f}{r['oracle_iou']:>8.2f}{r['n_regions']:>9}"
              f"{r['mean_region_purity']:>8.2f}{r['gt_grains']:>8}{r['grain_recall@0.5']:>7.2f}{r['grain_recall@0.75']:>7.2f}")
    miou = np.mean([r["oracle_iou"] for r in rows])
    grain_rows = [r for r in rows if r["type"] == "grain"]
    print(f"\nOracle mIoU (regions + perfect classifier, unassigned = wrong): {miou:.3f}")
    if grain_rows:
        print(f"Oracle mIoU, grain classes only: {np.mean([r['oracle_iou'] for r in grain_rows]):.3f}")
    print(f"Outputs in {out_dir}")


if __name__ == "__main__":
    main()
