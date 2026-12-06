import argparse
import glob
import os
import shutil
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

TARGET_SPACING = (2.0, 2.0, 3.0)
TARGET_HW = 200
T = 365 * 2

def clear_directory(directory):
    if os.path.exists(directory):
        shutil.rmtree(directory)
    os.makedirs(directory)

def get_bouding_boxes(ct, pt):
    ct_origin = np.array(ct.GetOrigin())
    pt_origin = np.array(pt.GetOrigin())

    ct_position_max = ct_origin + np.array(ct.GetSize()) * np.array(
        ct.GetSpacing()
    )
    pt_position_max = pt_origin + np.array(pt.GetSize()) * np.array(
        pt.GetSpacing()
    )

    return np.concatenate(
        [
            np.maximum(ct_origin, pt_origin),
            np.minimum(ct_position_max, pt_position_max),
        ],
        axis=0,
    )

def resample_data(
    input_image_dir,
    input_label_dir,
    output_pet_dir,
    output_ct_dir,
    output_label_dir,
    target_spacing=(2.0, 2.0, 3.0),
):
    patient_list = [
        os.path.basename(path).split("__")[0]
        for path in glob.glob(
            os.path.join(input_image_dir, "**", "*_CT*"),
            recursive=True,
        )
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputDirection([1, 0, 0, 0, 1, 0, 0, 0, 1])
    resampler.SetOutputSpacing(target_spacing)

    for patient in tqdm(patient_list, total=len(patient_list), desc="Processing patients"):
        ct = sitk.ReadImage(
            glob.glob(
                os.path.join(input_image_dir, "**", patient + "__CT*"),
                recursive=True,
            )[0]
        )
        pt = sitk.ReadImage(
            glob.glob(
                os.path.join(input_image_dir, "**", patient + "__PT*"),
                recursive=True,
            )[0]
        )
        labels = [
            (sitk.ReadImage(path), os.path.basename(path))
            for path in glob.glob(os.path.join(input_label_dir, patient + "*"))
        ]

        bounds = get_bouding_boxes(ct, pt)
        size = np.round((bounds[3:] - bounds[:3]) / target_spacing).astype(int)
        resampler.SetOutputOrigin(bounds[:3])
        resampler.SetSize([int(value) for value in size])

        resampler.SetInterpolator(sitk.sitkBSpline)
        ct = resampler.Execute(ct)
        pt = resampler.Execute(pt)
        sitk.WriteImage(ct, os.path.join(output_ct_dir, patient + "__CT.nii.gz"))
        sitk.WriteImage(pt, os.path.join(output_pet_dir, patient + "__PT.nii.gz"))

        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        for label_img, label_name in labels:
            label_img = resampler.Execute(label_img)
            sitk.WriteImage(label_img, os.path.join(output_label_dir, label_name))


def filter_subjects(info_df, rec_df_filtered, ct_dir, pet_dir, seg_dir):
    """
    Remove subjects without a recurence info at the 2-year cutoff
    """
    patient_list = info_df["PatientID"].tolist()
    filtered_patient_list = rec_df_filtered["PatientID"].tolist()

    for patient in tqdm(patient_list, total=len(patient_list), desc="Processing patients"):
        if patient not in filtered_patient_list:
            seg_path = os.path.join(seg_dir, patient + ".nii.gz")
            if os.path.exists(seg_path):
                os.remove(os.path.join(ct_dir, patient + "__CT.nii.gz"))
                os.remove(os.path.join(pet_dir, patient + "__PT.nii.gz"))
                os.remove(seg_path)


def keep_primary_tumour(rec_df_filtered, pet_dir, ct_dir, seg_dir):
    patient_list = rec_df_filtered["PatientID"].tolist()

    for patient in tqdm(patient_list, total=len(patient_list), desc="Processing patients"):
        seg_path = os.path.join(seg_dir, patient + ".nii.gz")
        seg_nii = nib.load(seg_path)
        seg = seg_nii.get_fdata()
        primary = (seg == 1).astype(np.uint8)
        if not np.any(primary):
            os.remove(os.path.join(ct_dir, patient + "__CT.nii.gz"))
            os.remove(os.path.join(pet_dir, patient + "__PT.nii.gz"))
            os.remove(seg_path)
        else:
            nib.save(
                nib.Nifti1Image(primary, seg_nii.affine, seg_nii.header),
                seg_path,
            )


def crop_pad_img(img_path, target_hw, pad_value=0):
    img = nib.load(img_path)
    data = img.get_fdata()
    affine = img.affine
    height, _, _ = data.shape

    if height > target_hw:
        start = (height - target_hw) // 2
        data = data[start:start + target_hw, start:start + target_hw, :]
    elif height < target_hw:
        pad_before = (target_hw - height) // 2
        pad_after = target_hw - height - pad_before
        data = np.pad(
            data,
            (
                (pad_before, pad_after),
                (pad_before, pad_after),
                (0, 0),
            ),
            mode="constant",
            constant_values=pad_value,
        )

    crop_img = nib.Nifti1Image(data, affine)
    nib.save(crop_img, img_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    data_dir = args.data_dir
    input_image_dir = os.path.join(data_dir, "imagesTr")
    input_label_dir = os.path.join(data_dir, "labelsTr")
    output_pet_dir = os.path.join(data_dir, "PET")
    output_ct_dir = os.path.join(data_dir, "CT")
    output_seg_dir = os.path.join(data_dir, "labels")

    rec_csv = os.path.join(data_dir, "hecktor2022_endpoint.csv")
    info_csv = os.path.join(data_dir, "hecktor2022_clinical_info.csv")
    rec_df = pd.read_csv(rec_csv)
    info_df = pd.read_csv(info_csv)
    rec_df_filtered = rec_df[
        (rec_df["Relapse"] == 1) | (rec_df["RFS"] > T)
    ]

    for directory in (output_pet_dir, output_ct_dir, output_seg_dir):
        clear_directory(directory)

    resample_data(
        input_image_dir,
        input_label_dir,
        output_pet_dir,
        output_ct_dir,
        output_seg_dir,
        TARGET_SPACING,
    )
    filter_subjects(
        info_df, rec_df_filtered, output_ct_dir, output_pet_dir, output_seg_dir
    )
    keep_primary_tumour(
        rec_df_filtered, output_pet_dir, output_ct_dir, output_seg_dir
    )

    for pet_file in [
        os.path.join(root, filename)
        for root, _, files in os.walk(output_pet_dir)
        for filename in files
    ]:
        crop_pad_img(pet_file, TARGET_HW)

    for ct_file in [
        os.path.join(root, filename)
        for root, _, files in os.walk(output_ct_dir)
        for filename in files
    ]:
        crop_pad_img(ct_file, TARGET_HW)

    for seg_file in [
        os.path.join(root, filename)
        for root, _, files in os.walk(output_seg_dir)
        for filename in files
    ]:
        crop_pad_img(seg_file, TARGET_HW)

    os.makedirs(os.path.join(output_pet_dir, "POSITIVE"), exist_ok=True)
    os.makedirs(os.path.join(output_ct_dir, "POSITIVE"), exist_ok=True)
    os.makedirs(os.path.join(output_seg_dir, "POSITIVE"), exist_ok=True)
    os.makedirs(os.path.join(output_pet_dir, "NEGATIVE"), exist_ok=True)
    os.makedirs(os.path.join(output_ct_dir, "NEGATIVE"), exist_ok=True)
    os.makedirs(os.path.join(output_seg_dir, "NEGATIVE"), exist_ok=True)

    # Group each retained patient's files by 2-year recurrence outcome
    for _, row in tqdm(
        rec_df_filtered.iterrows(),
        total=len(rec_df_filtered),
        desc="Processing patients",
    ):
        patient = row["PatientID"]
        seg_path = os.path.join(output_seg_dir, patient + ".nii.gz")
        if not os.path.exists(seg_path):
            continue

        if row["Relapse"] == 1 and row["RFS"] <= T:
            category = "POSITIVE"
        elif row["RFS"] > T:
            category = "NEGATIVE"
        else:
            raise ValueError("Should never reach this!")

        shutil.move(
            seg_path,
            os.path.join(output_seg_dir, category, patient + ".nii.gz"),
        )
        shutil.move(
            os.path.join(output_pet_dir, patient + "__PT.nii.gz"),
            os.path.join(output_pet_dir, category, patient + "__PT.nii.gz"),
        )
        shutil.move(
            os.path.join(output_ct_dir, patient + "__CT.nii.gz"),
            os.path.join(output_ct_dir, category, patient + "__CT.nii.gz"),
        )


if __name__ == "__main__":
    main()