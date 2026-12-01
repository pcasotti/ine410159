from __future__ import annotations

import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / ".cache" / "nyuv2_raw"
OUT = ROOT / "data" / "nyuv2_subset.npz"
H = 192
W = 256

REPO = "tanganke/nyuv2"
TRAIN_FILES = [f"data/train-{i:05d}-of-00008.parquet" for i in range(4)]
VAL_FILES = [f"data/val-{i:05d}-of-00006.parquet" for i in range(2)]

def get_parquet(remote: str, local: Path) -> Path:
    if local.exists():
        return local
    p = hf_hub_download(
        repo_id=REPO, filename=remote, repo_type="dataset",
        local_dir=str(RAW / "hf"), force_download=False,
    )
    shutil.move(p, local)
    return local

def load_shard(path: Path) -> tuple[np.ndarray, np.ndarray]:
    t = pq.read_table(path, columns=["image", "depth"])
    rgb = np.asarray(t.column("image").to_pylist(), dtype=np.float32)
    rgb = rgb.transpose(0, 2, 3, 1)
    depth = np.asarray(t.column("depth").to_pylist(), dtype=np.float32)[:, 0]
    out_rgb, out_depth = [], []
    for im, d in zip(rgb, depth):
        im_u8 = np.clip(im * 255.0, 0, 255).astype(np.uint8)
        out_rgb.append(cv2.resize(im_u8, (W, H), interpolation=cv2.INTER_AREA))
        d_small = cv2.resize(d, (W, H), interpolation=cv2.INTER_AREA)
        out_depth.append(d_small.astype(np.float16))
    return np.stack(out_rgb), np.stack(out_depth)

def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    print("Baixando/carregando shards de treino...")
    tr_rgb, tr_depth = [], []
    for remote in TRAIN_FILES:
        path = get_parquet(remote, RAW / ("shard_" + Path(remote).name))
        a, b = load_shard(path)
        tr_rgb.append(a)
        tr_depth.append(b)
    tr_rgb = np.concatenate(tr_rgb)[:400]
    tr_depth = np.concatenate(tr_depth)[:400]

    print("Baixando/carregando shards de validacao...")
    va_rgb, va_depth = [], []
    for remote in VAL_FILES:
        path = get_parquet(remote, RAW / ("shard_" + Path(remote).name))
        a, b = load_shard(path)
        va_rgb.append(a)
        va_depth.append(b)
    va_rgb = np.concatenate(va_rgb)[:100]
    va_depth = np.concatenate(va_depth)[:100]

    np.savez_compressed(
        OUT,
        train_rgb=tr_rgb, train_depth=tr_depth,
        val_rgb=va_rgb, val_depth=va_depth,
        image_size=np.array([H, W]),
        intrinsics=np.array([[207.5, 0.0, W / 2],
                             [0.0, 207.5, H / 2],
                             [0.0, 0.0, 1.0]], dtype=np.float32),
    )
    print(f"Salvo {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
    print("  treino:", tr_rgb.shape, " validacao:", va_rgb.shape)

    shutil.rmtree(RAW, ignore_errors=True)
    print("Shards brutos removidos.")

if __name__ == "__main__":
    main()
