import nibabel as nib
import numpy as np
from PIL import Image

def nii2npy(nii_path, spatial_index=None):
    """
    Covert NIfTI image to npy array and transpose accordingly
    """
    img_vol = nib.load(nii_path)
    data = img_vol.get_fdata().astype(np.float32).squeeze()
    if spatial_index:
        data = data.transpose(spatial_index)
    return data


def img2npy(img_path, mode=None):
    """Convert an image to a NumPy array, optionally setting its color mode."""
    with Image.open(img_path) as img:
        if mode is not None:
            img = img.convert(mode)
        return np.array(img)
