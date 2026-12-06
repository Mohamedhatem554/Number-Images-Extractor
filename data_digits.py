import numpy as np
from scipy.ndimage import shift, rotate
from sklearn.model_selection import train_test_split
from pathlib import Path

def load_dataset(dataset_name, seed=0):
    X, y = [], []
    shape = (0, 0)

    match dataset_name.strip().lower():
        case "sklearn":
            X, y = _sklearn_dataset()
            X = X / 16.0
            shape = (8, 8)
        case "uci":
            X, y, shape = _parse_csv_images()
            X = np.array([_augment_data(img, shape) for img in X])
        case "mnist":
            X_tr, y_tr, shape = _parse_mnist(
                "./Data/MNIST/train-images-idx3-ubyte",
                "./Data/MNIST/train-labels-idx1-ubyte"
            )
            X_te, y_te, _ = _parse_mnist(
                "./Data/MNIST/t10k-images-idx3-ubyte",
                "./Data/MNIST/t10k-labels-idx1-ubyte"
            )

            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X_tr), 5000, replace=False)
            X_tr, y_tr = X_tr[idx], y_tr[idx]
            return {"train": (X_tr, y_tr), "test": (X_te, y_te)}, shape
        case _:
            valid = ("sklearn", "uci")
            raise ValueError(f"Unknown dataset_name {dataset_name!r}. Expected one of: {', '.join(valid)}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    
    dic = {"train": (X_tr, y_tr), "test": (X_te, y_te)}

    return dic, shape

def _parse_csv_images(filepath="./Data/"):
    X, y = [], []
    folder = Path(filepath)

    if folder.is_dir():
        csv_files = sorted(folder.glob("*.csv"))
    elif folder.is_file():
        csv_files = [folder]
    else:
        raise FileNotFoundError(f"{folder} does not exist")

    shape = (0, 0)
    for file in csv_files:
        with Path(file).open() as f:
            lines = f.read().splitlines()

        i = 0
        while i < len(lines):
            stripped = lines[i].strip()
            if len(stripped) > 0 and all(c in '01' for c in stripped):
                break
            i += 1

        if i >= len(lines):
            continue

        width = len(lines[i].strip())
        height = width
        shape = (width, height)

        while i < len(lines):
            img = ""

            for _ in range(height):
                if i >= len(lines): 
                    break
                img += lines[i].strip()
                i += 1

            if len(img) != width * height:
                break

            img_array = np.array([int(c) for c in img], dtype=float)
            X.append(img_array)

            while i < len(lines) and lines[i].strip() == "":
                i += 1

            if i < len(lines):
                label = int(lines[i].strip())
                y.append(label)
                i += 1
    shape = (width, height)

    return np.array(X), np.array(y), shape

def _sklearn_dataset():
    from sklearn.datasets import load_digits
    return load_digits(return_X_y=True)

def _augment_data(X, y, num_augments=2):
    X_aug, y_aug = [X], [y]
    for _ in range(num_augments):
        # Randomly shift pixels up/down/left/right by up to 2 pixels
        shifted_x = np.array([shift(img.reshape(28, 28), 
                                    shift=(np.random.randint(-2, 3), np.random.randint(-2, 3)), 
                                    cval=0).flatten() for img in X])
        X_aug.append(shifted_x)
        y_aug.append(y)
    return np.vstack(X_aug), np.concatenate(y_aug)

def _parse_mnist(image_path, label_path):
    import struct
    with open(image_path, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))
        X = np.frombuffer(f.read(), dtype=np.uint8).reshape(num_images, rows * cols)

    with open(label_path, 'rb') as f:
        magic, num_labels = struct.unpack('>II', f.read(8))
        y = np.frombuffer(f.read(), dtype=np.uint8)

    X = X.astype(np.float32) / 255.0
    return X, y, (rows, cols)