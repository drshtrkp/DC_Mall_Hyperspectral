"""Read the HYDICE Washington DC Mall cube (1208 lines x 307 pixels x 191 bands).

Two formats are supported:
  * dc.tif - the public copy (Purdue MultiSpec / Hugging Face), a multi-page TIFF
  * dc.lan - the ERDAS 7.4 LAN copy used in the ECE 577 course (128-byte header, BIL)
"""
from __future__ import annotations

import os
import struct

import numpy as np

N_BANDS = 191
RGB_BANDS = (60, 27, 17)  # 1-based bands used for the standard DC Mall false-colour view


def read_lan(path: str) -> np.ndarray:
    """Read an ERDAS 7.x .lan file into (rows, cols, bands)."""
    with open(path, "rb") as f:
        header = f.read(128)
        magic = header[:6]
        if magic not in (b"HEAD74", b"HEADER"):
            raise ValueError(f"{path} is not an ERDAS LAN file (header {magic!r})")
        ipack, nbands = struct.unpack("<hh", header[6:10])
        if magic == b"HEAD74":
            ncols, nrows = struct.unpack("<ii", header[16:24])
        else:  # ERDAS 7.3 stores the image size as floats
            ncols, nrows = (int(v) for v in struct.unpack("<ff", header[16:24]))
        dtype = {0: np.uint8, 2: np.int16}.get(ipack)
        if dtype is None:
            raise ValueError(f"unsupported LAN pack type {ipack} (only 8- and 16-bit)")
        data = np.fromfile(f, dtype=dtype, count=nrows * nbands * ncols)
    # BIL: for every line, all bands of that line one after another
    return data.reshape(nrows, nbands, ncols).transpose(0, 2, 1)


def read_tif(path: str) -> np.ndarray:
    import tifffile

    cube = tifffile.imread(path)
    if cube.ndim != 3:
        raise ValueError(f"expected a 3-D cube in {path}, got shape {cube.shape}")
    # the band axis is the one with 191 entries (otherwise assume the shortest axis)
    band_axis = cube.shape.index(N_BANDS) if N_BANDS in cube.shape else int(np.argmin(cube.shape))
    return np.moveaxis(cube, band_axis, -1)


def load_dc(path: str) -> np.ndarray:
    """Return the cube as float32 (rows, cols, bands)."""
    ext = os.path.splitext(path)[1].lower()
    cube = read_lan(path) if ext == ".lan" else read_tif(path)
    return np.ascontiguousarray(cube, dtype=np.float32)


def make_synthetic(rows: int = 1208, cols: int = 307, bands: int = N_BANDS,
                   n_materials: int = 7, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A fake cube with the DC Mall shape, for checking the pipeline runs without the data.
    Seven smooth 'material' spectra are laid out in spatial blobs and noise is added."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    wl = np.linspace(0, 1, bands)
    spectra = np.stack([
        1000 + 800 * np.sin(2 * np.pi * (rng.uniform(0.5, 2) * wl + rng.uniform()))
        + 600 * rng.uniform() * wl for _ in range(n_materials)
    ])
    fields = gaussian_filter(rng.normal(size=(n_materials, rows, cols)), sigma=(0, 12, 12))
    labels = fields.argmax(0)
    cube = spectra[labels] + rng.normal(scale=120, size=(rows, cols, bands))
    return cube.astype(np.float32), labels
