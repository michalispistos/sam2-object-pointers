import argparse
import os
import shutil
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import label
from tqdm import tqdm

TARGET_DEPTH = 500

def clear_directory(directory):
    if os.path.exists(directory):
        shutil.rmtree(directory)
    os.makedirs(directory)

def find_largest_tumour(seg_data):
    labeled_mask, num_labels = label(seg_data)
    largest_region_mask = None
    largest_region_size = 0

    for region_idx in range(1, num_labels + 1):
        region_mask = (labeled_mask == region_idx).astype(np.uint8)
        region_size = np.sum(region_mask)
        if region_size > largest_region_size:
            largest_region_size = region_size
            largest_region_mask = region_mask

    return largest_region_mask

def create_unifocal_data(
    pet_img, ct_img, seg_img, subject_id, diagnosis,
    output_pet_dir, output_ct_dir, output_seg_dir,
):
    seg_data = seg_img.get_fdata()
    largest_tumour_mask = find_largest_tumour(seg_data)

    uni_seg_img = nib.Nifti1Image(largest_tumour_mask, affine=seg_img.affine)
    nib.save(
        uni_seg_img,
        os.path.join(output_seg_dir, diagnosis, subject_id + ".nii.gz"),
    )
    nib.save(
        pet_img,
        os.path.join(output_pet_dir, diagnosis, subject_id + ".nii.gz"),
    )
    nib.save(
        ct_img,
        os.path.join(output_ct_dir, diagnosis, subject_id + ".nii.gz"),
    )


def crop_img(img_path):
    img = nib.load(img_path)
    data = img.get_fdata()
    affine = img.affine

    data = data[100:300, 100:300, :]
    if data.shape[2] > TARGET_DEPTH:
        crop_start = (data.shape[2] - TARGET_DEPTH) // 2
        data = data[:, :, crop_start:crop_start + TARGET_DEPTH]

    nib.save(nib.Nifti1Image(data, affine), img_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    data_dir = args.data_dir
    base_dir = os.path.join(data_dir, "subjects")
    output_pet_dir = os.path.join(data_dir, "PET")
    output_ct_dir = os.path.join(data_dir, "CT")
    output_seg_dir = os.path.join(data_dir, "labels")

    for directory in (output_pet_dir, output_ct_dir, output_seg_dir):
        clear_directory(directory)

    csv_file = os.path.join(data_dir, "Clinical-Metadata-FDG-PET_CT-Lesions.csv")
    df = pd.read_csv(csv_file)
    cancer_df = df[df["diagnosis"] != "NEGATIVE"].copy()
    cancer_df = cancer_df.sort_values(["Subject ID", "Study Date"])
    cancer_df = cancer_df[
        cancer_df["Study Date"]
        == cancer_df.groupby("Subject ID")["Study Date"].transform("min")
    ].reset_index(drop=True)

    subjects = cancer_df[["Subject ID", "Study Date", "diagnosis"]].drop_duplicates()
    for _, row in tqdm(
        subjects.iterrows(),
        total=len(subjects),
        desc="Processing subjects",
    ):
        subject_id = row["Subject ID"]
        date_str = pd.to_datetime(row["Study Date"]).strftime("%m-%d-%Y")
        subject_path = os.path.join(base_dir, subject_id)
        diagnosis = row["diagnosis"]

        os.makedirs(os.path.join(output_pet_dir, diagnosis), exist_ok=True)
        os.makedirs(os.path.join(output_ct_dir, diagnosis), exist_ok=True)
        os.makedirs(os.path.join(output_seg_dir, diagnosis), exist_ok=True)

        for session in os.listdir(subject_path):
            if date_str not in session:
                continue

            session_dir = os.path.join(subject_path, session)
            pet_img = nib.load(os.path.join(session_dir, "SUV.nii.gz"))
            ct_img = nib.load(os.path.join(session_dir, "CTres.nii.gz"))
            seg_img = nib.load(os.path.join(session_dir, "SEG.nii.gz"))
            create_unifocal_data(
                pet_img, ct_img, seg_img, subject_id, diagnosis,
                output_pet_dir, output_ct_dir, output_seg_dir,
            )

    for output_dir in (output_pet_dir, output_ct_dir, output_seg_dir):
        for root, _, files in os.walk(output_dir):
            for filename in files:
                crop_img(os.path.join(root, filename))

if __name__ == "__main__":
    main()