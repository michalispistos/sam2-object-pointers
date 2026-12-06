import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

"""
Pearson Correlation Coefficient (PCC) study between radiomics and object pointers
"""

def get_non_constant_radio_features(rad_dir):
    rad_names = np.load(os.path.join(rad_dir, "feature_names.npy"))
    X_rad = [
        np.load(os.path.join(rad_dir, f"f{fold}", "X_test.npy")) 
        for fold in range(5)
    ]
    X_rad = np.concatenate(X_rad, axis=0)
    stds = np.std(X_rad, axis=0)
    keep = stds > 1e-12

    X_rad = X_rad[:, keep]
    rad_names = rad_names[keep]

    return X_rad, rad_names

def pool_obj_ptrs(X_ptr):
    return np.stack([np.asarray(ptr, dtype=np.float32).mean(axis=0) for ptr in X_ptr])

def pcc_pointer_radiomics(X_ptr, X_rad, ptr_names=None, rad_names=None):
    """
    X_ptr : array-like, shape [N, D]
    X_rad : array-like, shape [N, F]
        Radiomics features.
    ptr_names : list[str], optional
        Names for pointer dimensions.
    rad_names : list[str], optional
        Names for radiomics features.

    Returns
    -------
    corr_df : pd.DataFrame
        Pearson correlation matrix, rows=pointer dims, cols=radiomics features.
    """
    X_ptr = np.asarray(X_ptr)
    X_rad = np.asarray(X_rad)

    if X_ptr.ndim != 2:
        raise ValueError(f"X_ptr must be 2D [N, D], got shape {X_ptr.shape}")
    if X_rad.ndim != 2:
        raise ValueError(f"X_rad must be 2D [N, F], got shape {X_rad.shape}")
    if X_ptr.shape[0] != X_rad.shape[0]:
        raise ValueError(
            f"X_ptr and X_rad must have same number of samples. "
            f"Got {X_ptr.shape[0]} and {X_rad.shape[0]}"
        )

    _, D = X_ptr.shape
    _, F = X_rad.shape

    if ptr_names is None:
        ptr_names = [f"ptr_{i}" for i in range(D)]
    if rad_names is None:
        rad_names = [f"rad_{j}" for j in range(F)]

    corr = np.zeros((D, F), dtype=float)

    for i in range(D):
        x = X_ptr[:, i]
        for j in range(F):
            y = X_rad[:, j]
            if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                corr[i, j] = np.nan
            else:
                r, _ = pearsonr(x, y)
                corr[i, j] = r

    corr_df = pd.DataFrame(corr, index=ptr_names, columns=rad_names)
    return corr_df


def plot_pointer_radiomics_corr(
    corr_df,
    figsize=(12, 8),
    title=None,
    center=0.0,
    cmap="coolwarm",
):
    plt.figure(figsize=figsize)
    sns.heatmap(
        corr_df,
        cmap=cmap,
        center=center,
        vmin=-1,
        vmax=1,
        xticklabels=False,
        yticklabels=False,
    )
    if title is not None:
        plt.title(title)
    plt.xlabel("Radiomics feature",fontsize=18)
    plt.ylabel("Pointer dimension",fontsize=18)
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj_ptr_dir", type=str, help="Directory for object pointers")
    parser.add_argument("--rad_dir", type=str, help="Directory for radiomics")
    args = parser.parse_args()


    X_rad, rad_names = get_non_constant_radio_features(args.rad_dir)
    X_ptr = np.concatenate([
        pool_obj_ptrs(np.load(os.path.join(args.obj_ptr_dir, f"f{fold}", "X_test.npy"), allow_pickle=True))
        for fold in range(5)
    ], axis=0)

    corr_df = pcc_pointer_radiomics(X_ptr, X_rad, rad_names=rad_names)
    plot_pointer_radiomics_corr(corr_df)

if __name__ == "__main__":
    main()
