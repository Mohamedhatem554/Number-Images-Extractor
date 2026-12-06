import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import center_of_mass, shift

def load_and_preprocess_image(filepath, size=28):
    img = Image.open(filepath)
    img = ImageOps.exif_transpose(img)
    img = img.convert("L")
    
    # 1. Invert so background is black (0) and ink is white (255)
    img = ImageOps.invert(img)
    arr = np.asarray(img)
    
    # 2. Find the bounding box of the ink
    thresh = arr > 50 
    
    if thresh.any():
        rows = np.any(thresh, axis=1)
        cols = np.any(thresh, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        
        # Crop to the digit
        img = img.crop((cmin, rmin, cmax + 1, rmax + 1))

    # 3. Resize to 20x20 maintaining aspect ratio
    w, h = img.size
    if w > h:
        new_w = 20
        new_h = int(20 * h / w)
    else:
        new_h = 20
        new_w = int(20 * w / h)
        
    img = img.resize((new_w, new_h), Image.LANCZOS)

    # 4. Paste into 28x28 black canvas, centered
    canvas = Image.new("L", (28, 28), 0) 
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    canvas.paste(img, (paste_x, paste_y))
    
    # 5. Convert to numpy float 0.0 - 1.0
    arr = np.asarray(canvas, dtype=np.float32) / 255.0

    # 6. Center by Center of Mass (MNIST Standard)
    if arr.sum() > 0:
        cy, cx = center_of_mass(arr)
        shift_y = 14 - cy
        shift_x = 14 - cx
        arr = shift(arr, shift=(shift_y, shift_x), cval=0)

    return arr.flatten()