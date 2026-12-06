import argparse
import numpy as np
import umap
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.text import Annotation
from sklearn.neighbors import NearestNeighbors


def remove_empty(X, y):
    keep = np.array([x.shape[0] > 0 for x in X])
    print(f"Removed indices: {np.where(~keep)[0]}")
    X = X[keep]
    y = y[keep]
    return X, y


def vis_projection(
    X,
    y,
    title=None,
    class_names=None,
    seed=0,
    ax=None,
    show_legend=True,
    knn_k=3,
    class_markers=None,
):
    """
    Plot UMAP and measure k-NN purity for object pointers.
    """
    print("Filtering empty pointers...")
    X, y = remove_empty(X, y)
    X = np.stack([x.mean(axis=0) for x in X])  # Average across tumour slices

    neighbours = NearestNeighbors(n_neighbors=knn_k, metric="cosine").fit(X)
    # Omitting the query matrix excludes each sample from its own neighbours.
    indices = neighbours.kneighbors(return_distance=False)
    score = float(np.mean(y[indices] == y[:, None]))
    print(f"Cosine {knn_k}-NN same-class fraction: {score:.1%}")
    score_text = f"{knn_k}-NN purity: {score:.1%}"

    class_labels = np.unique(y) if class_names is None else np.arange(len(class_names))
    if class_names is None:
        class_names = tuple(str(label) for label in np.unique(y))

    emb = umap.UMAP(
        n_neighbors=15,
        n_components=2,
        metric="cosine",
        random_state=seed,
    ).fit_transform(X)

    cmap = ListedColormap(plt.colormaps["tab10"].colors[:len(class_names)])
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(6, 5))
    if title is None:
        title = "UMAP projection of object pointers"
    ax.set_title(title)
    if class_markers is None:
        scatter = ax.scatter(emb[:, 0], emb[:, 1], c=y, s=25, cmap=cmap)
        handles = scatter.legend_elements()[0] if show_legend else []
    else:
        handles = []
        for index, (label, name) in enumerate(zip(class_labels, class_names)):
            keep = y == label
            scatter = ax.scatter(
                emb[keep, 0], emb[keep, 1], s=25,
                color=cmap(index), marker=class_markers[index], label=name,
            )
            handles.append(scatter)
    if show_legend:
        legend = ax.legend(handles, class_names, loc="best")
        # Keep this outside the axes so it cannot affect the best-position search.
        score_label = Annotation(
            score_text,
            xy=(0, 0), xycoords=legend,
            xytext=(0, -4), textcoords="offset points",
            ha="left", va="top",
            fontsize=9,
            annotation_clip=False,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2),
        )
        ax.figure.add_artist(score_label)
    else:
        ax.text(
            0.02, 0.98, score_text,
            transform=ax.transAxes, ha="left", va="top", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2),
        )
    if standalone:
        plt.tight_layout()
        plt.show()
    return score


def main():
    parser = argparse.ArgumentParser(description="Visualize object pointers with UMAP.")
    parser.add_argument("--ptr_path", required=True, help="Path to the saved object pointers .npy file")
    parser.add_argument("--labels_path", required=True, help="Path to the saved labels .npy file")
    parser.add_argument("--title", default=None)
    parser.add_argument("--class_names", nargs="+", default=["Lung cancer", "Melanoma", "Lymphoma"])
    parser.add_argument("--knn_k", type=int, default=3,
                        help="Number of neighbours for the same-class fraction, excluding self.")
    args = parser.parse_args()

    X = np.load(args.ptr_path, allow_pickle=True)
    y = np.load(args.labels_path)
    vis_projection(X, y, title=args.title, class_names=args.class_names,
                   knn_k=args.knn_k)


if __name__ == "__main__":
    main()
