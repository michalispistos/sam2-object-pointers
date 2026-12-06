import argparse
import os
import pickle

import nibabel as nib
import numpy as np


def calculate_dataset_statistics(data_dir, image_files, seg_files):
    all_foreground = []

    for image_file, seg_file in zip(image_files, seg_files):
        image = nib.load(os.path.join(data_dir, image_file)).get_fdata()
        seg = nib.load(os.path.join(data_dir, seg_file)).get_fdata()
        all_foreground.append(image[seg > 0])

    values = np.concatenate(all_foreground)
    percentiles = np.percentile(values, [0.5, 50.0, 99.5])

    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p0.5": float(percentiles[0]),
        "p50": float(percentiles[1]),
        "p99.5": float(percentiles[2]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()
    data_dir = args.data_dir

    with open(os.path.join(data_dir, "split_final.pkl"), "rb") as file:
        split_data = pickle.load(file)

    for fold, fold_data in split_data["k_fold"].items():
        train_data = fold_data["inner_k_fold"][0]["train"]
        pet_files = [pet for pet, _, _ in train_data]
        ct_files = [ct for _, ct, _ in train_data]
        seg_files = [seg for _, _, seg in train_data]

        print("Fold {}".format(fold))
        for modality, image_files in (("PET", pet_files), ("CT", ct_files)):
            stats = calculate_dataset_statistics(data_dir, image_files, seg_files)
            print(modality)
            for name, value in stats.items():
                print("  {}: {:.4f}".format(name, value))


if __name__ == "__main__":
    main()