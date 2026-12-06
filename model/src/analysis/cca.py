import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import CCA

"""
Canonical Correlation Analysis (CCA) study between radiomics and object pointers
"""

def get_non_constant_radio_features(rad_dir):
    rad_names = np.load(os.path.join(rad_dir, "feature_names.npy"))
    X_rad_tr = [
        np.load(os.path.join(rad_dir, f"f{fold}", "X_train.npy")) 
        for fold in range(5)
    ]
    X_rad_ts = [
        np.load(os.path.join(rad_dir, f"f{fold}", "X_test.npy")) 
        for fold in range(5)
    ]
    stds = np.std(np.concatenate(X_rad_ts, axis=0), axis=0)
    keep = stds > 1e-12

    X_rad_tr = [X_f[:, keep] for X_f in X_rad_tr]
    X_rad_ts = [X_f[:, keep] for X_f in X_rad_ts]
    rad_names = rad_names[keep]

    return X_rad_tr, X_rad_ts, rad_names

def build_radiomics_groups(rad_names):
    """
    rad_names: List of radiomics feature names
    General grouping is contained within the feature name
    """
    rad_names = list(rad_names)
    groups = {
        "shape":     [i for i, n in enumerate(rad_names) if "shape" in n],
        "firstorder":[i for i, n in enumerate(rad_names) if "firstorder" in n],
        "glcm":      [i for i, n in enumerate(rad_names) if "glcm" in n],
        "gldm":      [i for i, n in enumerate(rad_names) if "gldm" in n],
        "glrlm":     [i for i, n in enumerate(rad_names) if "glrlm" in n],
        "glszm":     [i for i, n in enumerate(rad_names) if "glszm" in n],
        "ngtdm":     [i for i, n in enumerate(rad_names) if "ngtdm" in n],
    }
    return {k: v for k, v in groups.items() if len(v) > 0}

def pool_obj_ptrs(X_ptr):
    return np.stack([np.asarray(ptr, dtype=np.float32).mean(axis=0) for ptr in X_ptr])

def cca_cc1(
    X_ptr_train,
    X_rad_train,
    X_ptr_test,
    X_rad_test,
):
    """
    Focus on first canonical vairiate pair
    Return absolute canonical correlation
    """
    ptr_scaler = StandardScaler()
    rad_scaler = StandardScaler()

    X_ptr_train = ptr_scaler.fit_transform(X_ptr_train)
    X_ptr_test = ptr_scaler.transform(X_ptr_test)

    X_rad_train = rad_scaler.fit_transform(X_rad_train)
    X_rad_test = rad_scaler.transform(X_rad_test)

    cca = CCA(n_components=1, max_iter=1000, scale=False)
    cca.fit(X_ptr_train, X_rad_train)
    Xptr_c_test, Xrad_c_test = cca.transform(X_ptr_test, X_rad_test)

    cc1 = np.corrcoef(Xptr_c_test[:, 0], Xrad_c_test[:, 0])[0, 1]
    cc1 = abs(cc1)
    return cc1

def cca_bar_plot(results):
    results_df = pd.DataFrame(results)
    summary = (
        results_df
        .groupby("group")["cc1"]
        .agg(mean="mean", std="std", count="count")
        .reset_index()
        .sort_values("mean", ascending=False)
    )

    plt.figure(figsize=(6, 4))

    plt.bar(
        summary["group"],
        summary["mean"],
        yerr=summary["std"],
        capsize=4,
        width=0.8
    )

    plt.xlabel("Radiomics group", fontsize=14)
    plt.ylabel("CC1", fontsize=14)
    plt.title("CCA alignment by radiomics group", fontsize=15)

    plt.xticks(rotation=45, ha="right", fontsize=12)
    plt.yticks(fontsize=12)

    plt.ylim(bottom=0)
    plt.tight_layout()
    plt.show()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj_dir", type=str, help="Directory for object pointers")
    parser.add_argument("--rad_dir", type=str, help="Directory for radiomics")
    args = parser.parse_args()

    X_rad_tr_all, X_rad_ts_all, rad_names = get_non_constant_radio_features(args.rad_dir)
    groups = build_radiomics_groups(rad_names)
    results = []
    for fold in range(0, 5):
        X_ptr_tr = pool_obj_ptrs(np.load(os.path.join(args.obj_dir, f"f{fold}", "X_train.npy"), allow_pickle=True))
        X_ptr_ts = pool_obj_ptrs(np.load(os.path.join(args.obj_dir, f"f{fold}", "X_test.npy"), allow_pickle=True))
    
        X_rad_tr = X_rad_tr_all[fold]
        X_rad_ts = X_rad_ts_all[fold]

        for group_name, idx in groups.items():
            X_rad_tr_group = X_rad_tr[:, idx]
            X_rad_ts_group  = X_rad_ts[:, idx]

            cc1 = cca_cc1(
                X_ptr_tr,
                X_rad_tr_group,
                X_ptr_ts,
                X_rad_ts_group,
            )

            results.append({
                "fold": fold,
                "group": group_name,
                "cc1": cc1
            })

    cca_bar_plot(results)

if __name__ == "__main__":
    main()
