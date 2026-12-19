"""Turn a photo/scan of a handwritten digit into a network input.

The output format depends on the target size, so it matches the training data:

  28 -> MNIST   : 28x28 grayscale 0..1, digit in a 20x20 box, centered by center of mass
  8  -> sklearn : 8x8 block-averaged intensities 0..1 (like load_digits / 16)
  32 -> UCI     : 32x32 binary 0/1

Works for dark ink on light paper and light ink on dark background (auto-detected),
handles transparent PNGs, uneven lighting, specks of noise and EXIF rotation.
"""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

_RS = Image.Resampling

# work: resolution the digit is built at; inner: longest side of the digit inside it
_PRESETS = {
    28: dict(work=28, inner=20, binary=False, com=True,  block=1),
    8:  dict(work=32, inner=24, binary=False, com=False, block=4),
    32: dict(work=32, inner=28, binary=True,  com=False, block=1),
}


def _load_gray(path, max_side=1024):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    # Transparent PNGs: composite on white (convert("L") alone turns transparency black)
    if img.mode in ("RGBA", "LA", "P") and (img.mode != "P" or "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba)
    img = img.convert("L")
    if max(img.size) > max_side:  # big phone photos: shrink first (faster, less noise)
        img.thumbnail((max_side, max_side), _RS.LANCZOS)
    return np.asarray(img, dtype=np.float32)


def _otsu(x):
    """Otsu threshold for values in [0, 1]."""
    hist, _ = np.histogram(x, bins=256, range=(0, 1))
    p = hist / max(hist.sum(), 1)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    denom = omega * (1 - omega)
    denom[denom == 0] = np.nan
    between = (mu[-1] * omega - mu) ** 2 / denom
    if np.all(np.isnan(between)):
        return 0.5
    return (np.nanargmax(between) + 0.5) / 256


def _ink_map(gray):
    """Return float array in [0, 1]: 1 = ink, 0 = background."""
    # Ink is the minority of pixels, so the median is the background brightness.
    ink = 255.0 - gray if np.median(gray) > 127 else gray.copy()

    # Remove uneven lighting / shadows: subtract a large-window grey opening (the background).
    h, w = ink.shape
    k = max(15, min(h, w) // 3)
    ink = np.clip(ink - ndi.grey_opening(ink, size=(k, k)), 0, None)

    lo, hi = np.percentile(ink, 1), np.percentile(ink, 99.5)
    if hi - lo < 8:  # almost no contrast -> blank page
        raise ValueError("No digit found: the image has almost no contrast.")
    return np.clip((ink - lo) / (hi - lo), 0, 1)


def _clean(ink):
    """Drop specks of noise; return (cleaned grayscale, ink mask)."""
    mask = ink > _otsu(ink)
    labels, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        raise ValueError("No digit found in the image.")
    areas = ndi.sum(mask, labels, index=np.arange(1, n + 1))
    keep_ids = np.where(areas >= 0.05 * areas.max())[0] + 1  # keeps broken strokes, drops dust
    mask = np.isin(labels, keep_ids)
    # Keep a soft rim so anti-aliased edges survive
    soft = ndi.binary_dilation(mask, iterations=2)
    return ink * soft, mask


def load_and_preprocess_image(filepath, size=28):
    """Return a flat float32 array of length size*size (sizes 8, 28 or 32)."""
    if size not in _PRESETS:
        raise ValueError(f"Unsupported size {size}; expected one of {sorted(_PRESETS)}")
    cfg = _PRESETS[size]
    work, inner = cfg["work"], cfg["inner"]

    ink, mask = _clean(_ink_map(_load_gray(filepath)))

    # Crop to the digit
    rows, cols = np.where(mask)
    ink = ink[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    h, w = ink.shape

    # Scale longest side to `inner`, keep aspect ratio (never a 0-pixel side)
    scale = inner / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resample = _RS.BOX if scale < 1 else _RS.BICUBIC  # BOX = area average, best for shrinking
    small = Image.fromarray((ink * 255).astype(np.uint8)).resize((new_w, new_h), resample)

    # Centered paste on an empty canvas
    canvas = np.zeros((work, work), dtype=np.float32)
    y0, x0 = (work - new_h) // 2, (work - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = np.asarray(small, dtype=np.float32) / 255.0

    # MNIST convention: center by center of mass
    if cfg["com"] and canvas.sum() > 0:
        cy, cx = ndi.center_of_mass(canvas)
        canvas = ndi.shift(canvas, (work / 2 - cy, work / 2 - cx), order=1, cval=0)
        canvas = np.clip(canvas, 0, 1)

    if cfg["binary"]:
        canvas = (canvas > 0.5).astype(np.float32)

    # sklearn: 32x32 -> 8x8 by 4x4 block averaging (how load_digits was produced)
    b = cfg["block"]
    if b > 1:
        canvas = (canvas > 0.5).astype(np.float32)
        canvas = canvas.reshape(work // b, b, work // b, b).mean(axis=(1, 3))

    return canvas.astype(np.float32).ravel()


if __name__ == "__main__":
    # Self-test on synthetic digits: dark-on-light, light-on-dark, shadow gradient, noise.
    import sys
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import ImageDraw, ImageFont

    def make(digit, invert=False, shadow=False, noise=False):
        im = Image.new("L", (600, 500), 235)
        d = ImageDraw.Draw(im)
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 320)
        except OSError:
            font = ImageFont.load_default()
        d.text((190, 60), str(digit), fill=30, font=font)
        a = np.asarray(im, dtype=np.float32)
        if shadow:
            a *= np.linspace(1.0, 0.45, a.shape[1])[None, :]
        if noise:
            a += np.random.default_rng(0).normal(0, 12, a.shape)
            a[40:46, 40:46] = 0  # a speck
        a = np.clip(a, 0, 255)
        if invert:
            a = 255 - a
        return Image.fromarray(a.astype(np.uint8))

    cases = [("clean", {}), ("inverted", dict(invert=True)),
             ("shadow", dict(shadow=True)), ("noisy", dict(noise=True, shadow=True))]
    fig, axes = plt.subplots(len(cases), 3, figsize=(7, 2.4 * len(cases)))
    for r, (name, kw) in enumerate(cases):
        make(3, **kw).save("/tmp/t.png")
        for c, s in enumerate((28, 8, 32)):
            arr = load_and_preprocess_image("/tmp/t.png", s)
            assert arr.shape == (s * s,) and arr.dtype == np.float32
            assert 0 <= arr.min() and arr.max() <= 1
            axes[r, c].imshow(arr.reshape(s, s), cmap="gray")
            axes[r, c].set_title(f"{name} {s}x{s}", fontsize=8)
            axes[r, c].axis("off")
    plt.tight_layout()
    plt.savefig("/tmp/preview.png", dpi=80)
    print("OK")
