"""
visualization.py
----------------
Các hàm trực quan hóa kết quả clustering.
Không nhận y_true làm input trừ khi có chú thích rõ ràng là "bước đánh giá".
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from sklearn.metrics import silhouette_samples


# ---------------------------------------------------------------------------
# Cấu hình màu & style
# ---------------------------------------------------------------------------

PALETTE = "tab10"
FIG_DPI = 120


# ---------------------------------------------------------------------------
# 1. EDA
# ---------------------------------------------------------------------------

def plot_feature_distributions(X: pd.DataFrame, title: str = "Feature Distributions"):
    """Histogram + KDE cho từng feature."""
    n_features = X.shape[1]
    ncols = 2
    nrows = (n_features + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows))
    axes = axes.flatten()

    for i, col in enumerate(X.columns):
        sns.histplot(X[col], ax=axes[i], kde=True, color="steelblue", bins=20)
        axes[i].set_title(col)
        axes[i].set_xlabel("")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig


def plot_correlation_heatmap(X: pd.DataFrame, title: str = "Feature Correlation"):
    """Heatmap ma trận tương quan."""
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = X.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, square=True, linewidths=0.5)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_pairplot(X: pd.DataFrame, title: str = "Pairplot"):
    """Pair plot để xem mối quan hệ giữa các features."""
    g = sns.pairplot(X, diag_kind="kde", plot_kws={"alpha": 0.5, "s": 20})
    g.fig.suptitle(title, y=1.02, fontsize=13, fontweight="bold")
    return g.fig


# ---------------------------------------------------------------------------
# 2. Tìm số cluster tối ưu
# ---------------------------------------------------------------------------

def plot_elbow_silhouette(df_k: pd.DataFrame, best_k: int,
                          title: str = "Optimal K Selection"):
    """
    Vẽ biểu đồ Elbow (inertia) và Silhouette Score.

    Tham số:
        df_k   : DataFrame với cột k, inertia, silhouette (từ find_optimal_k)
        best_k : k được chọn
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Elbow
    axes[0].plot(df_k["k"], df_k["inertia"], "bo-", linewidth=2)
    axes[0].axvline(x=best_k, color="red", linestyle="--", alpha=0.7,
                    label=f"k={best_k}")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].set_title("Elbow Method")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Silhouette
    axes[1].plot(df_k["k"], df_k["silhouette"], "gs-", linewidth=2)
    axes[1].axvline(x=best_k, color="red", linestyle="--", alpha=0.7,
                    label=f"k={best_k}")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Score")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_silhouette_diagram(X: np.ndarray, labels: np.ndarray,
                            title: str = "Silhouette Diagram"):
    """
    Silhouette diagram chi tiết: hiển thị silhouette của từng mẫu,
    nhóm theo cluster.
    """
    n_clusters = len(set(labels[labels != -1]))
    sil_vals = silhouette_samples(X, labels)
    avg_sil = sil_vals.mean()

    fig, ax = plt.subplots(figsize=(9, 5))
    y_lower = 10
    colors = cm.get_cmap(PALETTE)(np.linspace(0, 1, n_clusters))

    for i, color in zip(sorted(set(labels[labels != -1])), colors):
        cluster_sil = np.sort(sil_vals[labels == i])
        size = len(cluster_sil)
        y_upper = y_lower + size
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_sil,
                          facecolor=color, alpha=0.7)
        ax.text(-0.05, y_lower + 0.5 * size, str(i))
        y_lower = y_upper + 10

    ax.axvline(x=avg_sil, color="red", linestyle="--",
               label=f"Avg Silhouette = {avg_sil:.3f}")
    ax.set_xlabel("Silhouette Coefficient")
    ax.set_ylabel("Cluster")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    return fig


def plot_gmm_bic_aic(df_gmm: pd.DataFrame, best_k: int,
                     title: str = "GMM Model Selection (BIC / AIC)"):
    """Vẽ BIC và AIC theo số component GMM."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df_gmm["k"], df_gmm["bic"], "bo-", label="BIC", linewidth=2)
    ax.plot(df_gmm["k"], df_gmm["aic"], "rs-", label="AIC", linewidth=2)
    ax.axvline(x=best_k, color="green", linestyle="--", alpha=0.7,
               label=f"Best k={best_k} (BIC)")
    ax.set_xlabel("Number of Components (k)")
    ax.set_ylabel("Score")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_kdistance(k_distances: np.ndarray, suggested_eps: float,
                   title: str = "k-Distance Graph (DBSCAN eps)"):
    """k-Distance graph để chọn eps cho DBSCAN."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(k_distances, color="steelblue", linewidth=1.5)
    ax.axhline(y=suggested_eps, color="red", linestyle="--",
               label=f"Suggested eps ≈ {suggested_eps:.3f}")
    ax.set_xlabel("Points sorted by k-distance")
    ax.set_ylabel("k-Distance")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Trực quan hóa kết quả clustering (2D)
# ---------------------------------------------------------------------------

def plot_2d_clusters(X_2d: np.ndarray, labels: np.ndarray,
                     title: str = "", ax=None, show_noise: bool = True):
    """
    Scatter plot 2D, tô màu theo cluster label.
    Noise points (label -1) được vẽ màu xám.
    """
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(7, 5))

    unique_labels = sorted(set(labels))
    cmap = cm.get_cmap(PALETTE)
    non_noise = [l for l in unique_labels if l != -1]
    colors = {l: cmap(i / max(len(non_noise) - 1, 1))
              for i, l in enumerate(non_noise)}
    colors[-1] = (0.5, 0.5, 0.5, 0.5)   # noise = xám

    for lbl in unique_labels:
        if lbl == -1 and not show_noise:
            continue
        mask = labels == lbl
        label_str = f"Cluster {lbl}" if lbl != -1 else "Noise"
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=[colors[lbl]], label=label_str,
                   s=30, alpha=0.8, edgecolors="none")

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(markerscale=1.5, fontsize=8)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True, alpha=0.2)

    if own_fig:
        plt.tight_layout()
        return fig


def plot_all_methods_2d(X_2d: np.ndarray, labels_dict: dict,
                        reduction_name: str = "PCA"):
    """
    So sánh tất cả phương pháp trong một lưới subplot 2D.
    """
    n = len(labels_dict)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    axes = np.array(axes).flatten()

    for i, (name, labels) in enumerate(labels_dict.items()):
        plot_2d_clusters(X_2d, labels, title=name, ax=axes[i])

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Clustering Results on {reduction_name} Projection",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Đánh giá (bước cuối — có dùng y_true)
# ---------------------------------------------------------------------------

def plot_cluster_label_matrix(y_true: np.ndarray, labels: np.ndarray,
                              true_names=None, title: str = ""):
    """
    ⚠️  Hàm này dùng y_true — CHỈ gọi ở bước đánh giá cuối.
    Vẽ contingency matrix: cluster (hàng) vs. true label (cột).
    """
    y_true = np.asarray(y_true)
    mask = labels != -1
    cm_df = pd.crosstab(
        pd.Series(labels[mask], name="Cluster"),
        pd.Series(y_true[mask], name="True Label"),
    )
    if true_names is not None:
        cm_df.columns = [true_names[c] for c in cm_df.columns]

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues",
                linewidths=0.5, ax=ax)
    ax.set_title(f"Cluster vs True Label — {title}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_ground_truth_vs_predicted(X_2d: np.ndarray,
                                   y_true: np.ndarray,
                                   labels_pred: np.ndarray,
                                   true_names=None,
                                   method_name: str = "",
                                   reduction_name: str = "PCA"):
    """
    ⚠️  Hàm này dùng y_true — CHỈ gọi ở bước đánh giá cuối.
    Vẽ 2 subplot: Ground Truth bên trái, Predicted bên phải.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    plot_2d_clusters(X_2d, y_true, title="Ground Truth", ax=axes[0])
    if true_names is not None:
        handles = axes[0].get_legend_handles_labels()
        axes[0].legend(
            *handles,
            labels=[true_names[int(l.split()[-1])]
                    if "Cluster" in l else l
                    for l in handles[1]],
            fontsize=8,
        )

    plot_2d_clusters(X_2d, labels_pred, title=f"Predicted — {method_name}",
                     ax=axes[1])

    fig.suptitle(f"Ground Truth vs Predicted ({reduction_name})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_metrics_heatmap(df_results: pd.DataFrame,
                         metrics=None,
                         title: str = "Clustering Methods Comparison"):
    """Heatmap so sánh tất cả phương pháp × chỉ số."""
    if metrics is None:
        metrics = ["silhouette", "davies_bouldin", "calinski_harabasz",
                   "ARI", "NMI", "Purity", "ACC", "V_Measure"]
    cols = [c for c in metrics if c in df_results.columns]
    sub = df_results[cols]

    # Chuẩn hóa về [0,1] để dễ so sánh (davies_bouldin: thấp = tốt → đảo lại)
    norm = sub.copy()
    for col in cols:
        rng = sub[col].max() - sub[col].min()
        if rng > 0:
            if col == "davies_bouldin":
                norm[col] = 1 - (sub[col] - sub[col].min()) / rng
            else:
                norm[col] = (sub[col] - sub[col].min()) / rng

    fig, ax = plt.subplots(figsize=(max(10, len(cols) * 1.4),
                                     max(4, len(sub) * 0.7)))
    sns.heatmap(norm, annot=sub.values, fmt=".3f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, vmin=0, vmax=1)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Cluster Profile
# ---------------------------------------------------------------------------

def plot_cluster_profiles(X: pd.DataFrame, labels: np.ndarray,
                          feature_names=None,
                          title: str = "Cluster Profiles (Mean ± Std)"):
    """
    Bar chart trung bình từng feature theo cluster (sau StandardScaler).
    """
    df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(
        X, columns=feature_names or [f"f{i}" for i in range(X.shape[1])])
    df["cluster"] = labels
    df = df[df["cluster"] != -1]

    profile = df.groupby("cluster").mean()
    err = df.groupby("cluster").std()

    fig, ax = plt.subplots(figsize=(10, 5))
    profile.T.plot(kind="bar", ax=ax, yerr=err.T.values, capsize=4,
                   colormap=PALETTE, alpha=0.85)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Mean Value (scaled)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(title="Cluster")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    return fig
