import numpy as np
from scipy.spatial.distance import directed_hausdorff

"""
Segmentation Evaluation Metrics
"""

def dice(y_true, y_pred, class_id=None):
    """
    DICE coefficient
    O: Background
    1: Foreground
    """
    if class_id is not None:
        y_true = y_true == class_id
        y_pred = y_pred == class_id

    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    intersection = np.sum(y_true * y_pred)
    return (2.0 * intersection) / (np.sum(y_true) + np.sum(y_pred) + 1e-7)

def iou(y_true, y_pred):
    """
    Intersection over Union
    """
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    intersection = np.sum(y_true * y_pred)
    union = np.sum(y_true) + np.sum(y_pred) - intersection
    return intersection / (union + 1e-7)

def hd(y_true, y_pred, pred_spacing=None):
    """
    Hausdorff Distance
    """
    y_true_points = np.argwhere(y_true == 1).astype(np.float64)
    y_pred_points = np.argwhere(y_pred == 1).astype(np.float64)
    if pred_spacing is not None:
        pred_spacing = np.array(pred_spacing)
        y_true_points *= pred_spacing
        y_pred_points *= pred_spacing
    d1 = directed_hausdorff(y_true_points, y_pred_points)[0]
    d2 = directed_hausdorff(y_pred_points, y_true_points)[0]
    return max(d1, d2)

def recall(y_true, y_pred, class_id=1):
    """
    Slice wise tumour presense
    """
    y_true_presence = np.any(y_true == class_id, axis=(1, 2))
    y_pred_presence = np.any(y_pred == class_id, axis=(1, 2))

    true_positives = np.sum(y_true_presence & y_pred_presence)
    false_negatives = np.sum(y_true_presence & ~y_pred_presence)
    
    recall = true_positives / (true_positives + false_negatives + 1e-7)
    return recall

def precision(y_true, y_pred, class_id=1):
    """
    Slice wise tumour presense
    """
    y_true_presence = np.any(y_true == class_id, axis=(1, 2))
    y_pred_presence = np.any(y_pred == class_id, axis=(1, 2))

    true_positives = np.sum(y_true_presence & y_pred_presence)
    false_positives = np.sum(~y_true_presence & y_pred_presence)
    
    precision = true_positives / (true_positives + false_positives + 1e-7)
    return precision
