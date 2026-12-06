import matplotlib.pyplot as plt
import ipywidgets as widgets
import numpy as np
from IPython.display import display
from PIL import Image
import torch
from skimage import measure

"""
Methods potentially useful for plotting/visualisation purposes
"""

def show_mask(mask, ax, color_code=None, show_contour=False):
    """
    Visualise 2D mask (filled or just the countour)
    """
    if color_code is None:
        cmap = plt.get_cmap("tab10")
        color = np.array([*cmap(0)[:3], 0.6])
    else:
        color = color_code
    mask = mask.astype(np.uint8)
    if show_contour:
        contours = measure.find_contours(mask, 0.5)
        contour_color = "white"
        for contour in contours:
            ax.plot(contour[:, 1], contour[:, 0], linewidth=1.7, color=contour_color)
    else:
        h, w = mask.shape[-2:]
        mask_img = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
        ax.imshow(mask_img)

def show_box(box, ax, edgecolor="green"):
    """
    Visualise 2D bounding box
    Box format: [x0, y0, x1, y1]
    Top-left corner point: (x0, y0)
    Bottom-right conrner point: (x1, y1)
    """
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor=edgecolor, facecolor=(0, 0, 0, 0), lw=2))


def show_slice(img, slice_idx, seg=None, show_contour=False):
    """
    Visualise 2D axial slice
    [Optionally] also visualise segmentation masl
    """
    plt.figure(figsize=(6, 4))
    plt.axis("off")
    plt.title(f"Slice {slice_idx}")
    vol_slc = img[slice_idx]
    if torch.is_tensor(vol_slc):
        vol_slc = vol_slc.cpu().numpy()
    vol_slc = vol_slc.transpose(1,2,0).astype(np.uint8)
    vol_slc = Image.fromarray(vol_slc, mode="RGB")
    plt.imshow(vol_slc)
    if seg is not None:
        show_mask((seg[slice_idx] > 0.0), plt.gca(), show_contour=show_contour)

def display_img_slicer(img, seg=None, show_contour=False, start_frame=0, end_frame=None):
    if end_frame is None:
        end_frame = len(img) - 1
    def update_slice(slice_idx):
        show_slice(img=img, slice_idx=slice_idx, seg=seg, show_contour=show_contour)
    slider = widgets.IntSlider(min=start_frame, max=end_frame, step=1, description="Slice")
    out = widgets.interactive(update_slice, slice_idx=slider)
    display(out)
