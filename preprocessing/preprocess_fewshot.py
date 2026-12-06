import argparse
import os
import shutil
import numpy as np
from PIL import Image
from tqdm import tqdm

def clear_directory(directory):
    if os.path.exists(directory):
        shutil.rmtree(directory)
    os.makedirs(directory)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    data_dir = args.data_dir
    raw_dir = os.path.join(data_dir, "raw")
    output_img_dir = os.path.join(data_dir, "images")
    output_seg_dir = os.path.join(data_dir, "labels")
    class_names = sorted(name for name in os.listdir(raw_dir)
                         if os.path.isdir(os.path.join(raw_dir, name)))

    # Check pairing before writing the prepared dataset.
    samples = []
    for class_name in class_names:
        folder = os.path.join(raw_dir, class_name)
        filenames = os.listdir(folder)
        image_names = {os.path.splitext(name)[0] for name in filenames if name.endswith(".jpg")}
        mask_names = {os.path.splitext(name)[0] for name in filenames if name.endswith(".png")}
        if image_names != mask_names:
            raise ValueError(
                f"Unpaired files in {folder}: images without masks {sorted(image_names - mask_names)}, "
                f"masks without images {sorted(mask_names - image_names)}"
            )
        if not image_names:
            raise ValueError(f"No image/mask pairs found in {folder}")
        samples.extend((class_name, name) for name in sorted(image_names))

    if not samples:
        raise ValueError(f"No image/mask pairs found in {raw_dir}")

    for directory in (output_img_dir, output_seg_dir):
        clear_directory(directory)

    for class_name in class_names:
        os.makedirs(os.path.join(output_img_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(output_seg_dir, class_name), exist_ok=True)

    for class_name, name in tqdm(samples, total=len(samples), desc="Processing images"):
        img_path = os.path.join(raw_dir, class_name, name + ".jpg")
        seg_path = os.path.join(raw_dir, class_name, name + ".png")
        with Image.open(img_path) as image, Image.open(seg_path) as mask_image:
            if image.size != mask_image.size:
                print(f"Image/mask dimensions differ for {class_name}/{name}")
                continue
            mask = np.array(mask_image.convert("L"))
        # Follow HSNet's FSS-1000 decoding: grayscale >= 128 is foreground.
        seg = (mask >= 128).astype(np.uint8)
        shutil.copy2(img_path, os.path.join(output_img_dir, class_name, name + ".jpg"))
        Image.fromarray(seg).save(os.path.join(output_seg_dir, class_name, name + ".png"))


if __name__ == "__main__":
    main()
