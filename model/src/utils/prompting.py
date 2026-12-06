import numpy as np

"""
SAM2 related prompting related methods
"""

def get_all_obj_slices(seg):
    obj_slices = np.where(np.any(seg == 1, axis=(1, 2)))[0]
    return obj_slices

def get_center_obj_slice(seg):
    """
    Centre object slice selection
    """
    obj_slices = get_all_obj_slices(seg)
    if len(obj_slices) == 0:
        return None
    center_idx = obj_slices[len(obj_slices) // 2]
    return center_idx

def get_eq_split_obj_slices(seg, num_slices=1):
    """
    Return evenly spaced axial slice indices from the segmented object in the 3D image.
    """
    obj_slices = get_all_obj_slices(seg)
    if len(obj_slices) == 0:
        return []

    if num_slices == 1:
        return [obj_slices[len(obj_slices) // 2]]
    elif num_slices >= len(obj_slices):
        return list(obj_slices)
    else:
        indices = np.linspace(0, len(obj_slices) - 1, num_slices, dtype=int)
        return obj_slices[indices]
    
def get_random_split_obj_slices(seg, num_slices=1, rng=None):
    """
    Return random axial slice indices from the segmented object in the 3D image.
    """
    obj_slices = get_all_obj_slices(seg)
    if len(obj_slices) == 0:
        return []
    
    if num_slices >= len(obj_slices):
        return list(obj_slices)
    else:
        generator = rng if rng is not None else np.random
        return sorted(generator.choice(obj_slices, size=num_slices, replace=False).tolist())

def generate_bbox(ann, noise=0.1, constant_noise=False, rng=None):
    """
    Generate bbox with noise
    Noise to expand bbox - more relaistic (only increase bbox to simulate human error)
    """
    binary_mask = (ann > 0).astype(np.uint8)
    y_indices, x_indices = np.where(binary_mask > 0)
    # Calculate bboxu
    if len(x_indices) > 0 and len(y_indices) > 0:
        x_min = np.min(x_indices)
        x_max = np.max(x_indices)
        y_min = np.min(y_indices)
        y_max = np.max(y_indices)

        # Add noise
        bbox_width = x_max - x_min
        bbox_height = y_max - y_min
        if constant_noise:
            noise_x = [bbox_width * noise] * 2
            noise_y = [bbox_height * noise] * 2 
        else:
            generator = rng if rng is not None else np.random
            noise_x = generator.uniform(0, bbox_width * noise, size=2)
            noise_y = generator.uniform(0, bbox_height * noise, size=2)
        x_min = x_min - noise_x[0]
        x_max = x_max + noise_x[1]
        y_min = y_min - noise_y[0]
        y_max = y_max + noise_y[1]

        bbox = np.array([x_min, y_min, x_max, y_max], dtype=np.float32)
    else:
        bbox = None
    return bbox

def create_bboxs(
        loader,
        batch_size=1,
        bbox_noise=0.1,
        num_prompts=1,
        prompt_slice_selection="uniform",
        constant_noise=False,
        seed=None,
        ):
    """Create prompts in loader order; use an unshuffled loader with augmentation disabled."""
    rng = np.random.default_rng(seed) if seed is not None else None
    prompt_dict = {}
    for i, batch in enumerate(loader):
        segs = batch["label"]
        for j, gt in enumerate(segs):
            sample_idx = i * batch_size + j  # Sample idx
            gt_np = gt.numpy()
            if np.all(gt_np == 0):
                slice_idxs = []
                bboxs = []
            else:
                if prompt_slice_selection == "uniform":
                    slice_idxs = get_eq_split_obj_slices(gt_np, num_slices=num_prompts)
                elif prompt_slice_selection == "random":
                    slice_idxs = get_random_split_obj_slices(gt_np, num_slices=num_prompts, rng=rng)
                else:
                    raise ValueError(f"Unknown prompt slice selection method: {prompt_slice_selection}")
                bboxs = []
                for slice_idx in slice_idxs:
                    bbox = generate_bbox(gt_np[slice_idx], noise=bbox_noise, constant_noise=constant_noise, rng=rng)
                    bboxs.append(bbox)
            prompt_dict[sample_idx] = {
                "slice_idxs": slice_idxs, "bboxs": bboxs,
                "points": [None] * len(slice_idxs), "labels": [None] * len(slice_idxs),
            }
    return prompt_dict
