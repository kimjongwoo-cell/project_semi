import os
import glob
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread

def inspect_csv_folder(user_dir: str, fallback_dir: str = "/mnt/data"):
    search_dirs = [user_dir, fallback_dir]

    csv_files = []
    for d in search_dirs:
        if os.path.exists(d):
            csv_files.extend(glob.glob(os.path.join(d, "*.csv")))

    print("Searched directories:", search_dirs)
    print(f"Found {len(csv_files)} CSV file(s).")

    if not csv_files:
        print("No CSV files found in either location.")
        return

    for f in csv_files[:10]:
        print(" -", f)

    sample_path = csv_files[0]
    print("\nInspecting:", sample_path)

    df = pd.read_csv(sample_path, header=None)
    print("DataFrame shape:", df.shape)

    arr = df.values
    n_pixels = arr.size
    print("Total pixel entries:", n_pixels)

    if df.shape[1] == 1 or df.shape[0] == 1:
        s = math.isqrt(n_pixels)
        print("Integer sqrt(n_pixels) =", s)
        if s * s == n_pixels:
            img = arr.reshape(s, s)
            print("Reshaped flattened data to square image:", img.shape)
        else:
            print("Flattened data length is not perfect square. Using original shape", df.shape)
            img = arr.reshape(df.shape)
    else:
        img = arr.astype(np.float32)
        print("Using dataframe shape as image shape:", img.shape)

    print("Pixel stats (before normalization):")
    print(f"  min = {img.min()}, max = {img.max()}, mean = {img.mean()}")

    img_disp = (img - img.min()) / (img.max() - img.min()) if img.max() != img.min() else np.zeros_like(img)

    plt.figure(figsize=(5, 5))
    plt.imshow(img_disp, cmap="gray")
    plt.title("Preview: " + os.path.basename(sample_path))
    plt.axis("off")
    plt.show()

def inspect_folder(user_dir: str, fallback_dir: str = "/mnt/data"):
    search_dirs = [user_dir, fallback_dir]

    files = []
    for d in search_dirs:
        if os.path.exists(d):
            files.extend(glob.glob(os.path.join(d, "*.csv")))
            files.extend(glob.glob(os.path.join(d, "*.tif")))
            files.extend(glob.glob(os.path.join(d, "*.tiff")))

    print("Searched directories:", search_dirs)
    print(f"Found {len(files)} file(s).")

    if not files:
        print("No CSV/TIF files found in either location.")
        return

    for f in files[:10]:
        print(" -", f)

    sample_path = files[0]
    print("\nInspecting:", sample_path)

    ext = os.path.splitext(sample_path)[-1].lower()
    if ext == ".csv":
        df = pd.read_csv(sample_path, header=None)
        arr = df.values.astype(np.float32)
    else:
        arr = imread(sample_path).astype(np.float32)

    print("Array shape:", arr.shape)
    print("Pixel stats (before normalization):")
    print(f"  min = {arr.min()}, max = {arr.max()}, mean = {arr.mean()}")

    img_disp = (arr - arr.min()) / (arr.max() - arr.min()) if arr.max() != arr.min() else np.zeros_like(arr)

    plt.figure(figsize=(5, 5))
    plt.imshow(img_disp, cmap="gray")
    plt.title("Preview: " + os.path.basename(sample_path))
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    user_dir = r"C:\Users\user\Desktop\beam\tif"
    inspect_folder(user_dir)