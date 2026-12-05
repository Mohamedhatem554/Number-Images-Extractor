import numpy as np
from PIL import Image, ImageOps

def load_and_preprocess_image(filepath, size=8):
    img = Image.open(filepath)
    img = ImageOps.exif_transpose(img)
    img = img.convert("L")
    
    # Convert to numpy to find the "ink"
    arr = np.asarray(img)
    
    # Threshold: find pixels darker than the average background
    # This isolates the digit from the wall/paper
    thresh = arr < np.mean(arr) 
    
    if thresh.any():
        # Find the bounding box of the dark pixels
        rows = np.any(thresh, axis=1)
        cols = np.any(thresh, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        
        # Crop to the digit (with a small padding)
        pad = max(2, int(0.1 * (rmax - rmin + cmax - cmin) / 2))
        rmin = max(0, rmin - pad)
        rmax = min(arr.shape[0] - 1, rmax + pad)
        cmin = max(0, cmin - pad)
        cmax = min(arr.shape[1] - 1, cmax + pad)
        
        img = img.crop((cmin, rmin, cmax, rmax))

    # Now resize to the target size
    img = img.resize((size, size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0

    # Invert if the background is light (paper/wall)
    if arr.mean() > 0.5:
        arr = 1.0 - arr

    # Re-stretch to full 0..1 range
    lo, hi = arr.min(), arr.max()
    if hi > lo:
        arr = (arr - lo) / (hi - lo)

    return arr.flatten()