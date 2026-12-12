"""Tiling / stitching exactly as upstream polarlakes/core/inference/sentinel2.py
(_tile_image_overlap / _reassemble_tiles): 480x480 tiles, 100 px overlap, zero padding at the
bottom/right, mean of overlapping predictions."""
import numpy as np


def grid(shape, tile=480, overlap=100):
    H, W = shape[:2]
    s = tile - overlap
    nx = ((H - overlap) // s) + 1
    ny = ((W - overlap) // s) + 1
    return nx, ny, nx * s + overlap, ny * s + overlap


def tile_image(arr, tile=480, overlap=100):
    """arr (H, W, C) -> tiles (N, tile, tile, C), positions [(row, col)], padded shape."""
    nx, ny, PH, PW = grid(arr.shape, tile, overlap)
    s = tile - overlap
    pad = np.zeros((PH, PW) + arr.shape[2:], arr.dtype)
    pad[: arr.shape[0], : arr.shape[1]] = arr
    tiles, pos = [], []
    for i in range(nx):
        for j in range(ny):
            tiles.append(pad[i * s: i * s + tile, j * s: j * s + tile])
            pos.append((i * s, j * s))
    return np.stack(tiles), pos, (PH, PW)


def reassemble(pred_tiles, pos, padded_shape, out_shape, tile=480):
    """Mean of overlapping tile predictions, cropped to out_shape (H, W)."""
    acc = np.zeros(padded_shape, "float64")
    cnt = np.zeros(padded_shape, "float64")
    for p, (a, b) in zip(pred_tiles, pos):
        acc[a: a + tile, b: b + tile] += p
        cnt[a: a + tile, b: b + tile] += 1
    return (acc / np.maximum(cnt, 1))[: out_shape[0], : out_shape[1]].astype("float32")
