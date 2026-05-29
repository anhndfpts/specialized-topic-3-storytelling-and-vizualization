"""
evaluation.py
-------------
Đánh giá chất lượng clustering.

- intrinsic_eval : KHÔNG dùng label — Silhouette, Davies-Bouldin, Calinski-Harabasz
- extrinsic_eval : DÙNG label (chỉ gọi ở bước cuối) — ARI, NMI, FMI, Purity, ACC
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    fowlkes_mallows_score,
    homogeneity_completeness_v_measure,
)


# ---------------------------------------------------------------------------
# 1. Đánh giá nội tại (Intrinsic) — KHÔNG dùng label
# ---------------------------------------------------------------------------

def intrinsic_eval(X: np.ndarray, labels: np.ndarray, name: str = "") -> dict:
    """
    Tính các chỉ số nội tại. Noise points (label == -1) bị loại trước khi tính.

    Trả về dict với các key:
        method, n_clusters, n_noise,
        silhouette, davies_bouldin, calinski_harabasz
    """
    mask = labels != -1
    X_clean = X[mask]
    labels_clean = labels[mask]
    n_unique = len(set(labels_clean))

    if n_unique < 2:
        return {
            "method": name,
            "n_clusters": n_unique,
            "n_noise": int((~mask).sum()),
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
        }

    return {
        "method": name,
        "n_clusters": n_unique,
        "n_noise": int((~mask).sum()),
        "silhouette": silhouette_score(X_clean, labels_clean),
        "davies_bouldin": davies_bouldin_score(X_clean, labels_clean),
        "calinski_harabasz": calinski_harabasz_score(X_clean, labels_clean),
    }


# ---------------------------------------------------------------------------
# 2. Đánh giá ngoại (Extrinsic) — DÙNG label (chỉ ở bước cuối)
# ---------------------------------------------------------------------------

def purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Tính Purity: tỷ lệ mẫu được gán đúng class đa số trong cluster."""
    contingency = pd.crosstab(y_pred, y_true).values
    return float(contingency.max(axis=1).sum() / len(y_true))


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Clustering Accuracy (ACC) dùng Hungarian Algorithm để tìm ánh xạ
    tối ưu giữa cluster ID và class ID.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_classes = max(y_true.max(), y_pred.max()) + 1
    cost = np.zeros((n_classes, n_classes), dtype=int)
    for p, t in zip(y_pred, y_true):
        cost[p, t] += 1
    row_ind, col_ind = linear_sum_assignment(-cost)
    return float(cost[row_ind, col_ind].sum() / len(y_true))


def extrinsic_eval(y_true: np.ndarray, labels: np.ndarray,
                   name: str = "") -> dict:
    """
    ⚠️  CHỈ GỌI HÀM NÀY SAU KHI ĐÃ QUYẾT ĐỊNH PHƯƠNG PHÁP CLUSTERING.
    Noise points (label == -1) bị loại trước khi tính.

    Trả về dict với các key:
        method, ARI, NMI, FMI, Purity, ACC,
        Homogeneity, Completeness, V_Measure
    """
    y_true = np.asarray(y_true)
    mask = labels != -1
    y_t = y_true[mask]
    y_p = labels[mask]

    h, c, v = homogeneity_completeness_v_measure(y_t, y_p)

    return {
        "method": name,
        "ARI": adjusted_rand_score(y_t, y_p),
        "NMI": normalized_mutual_info_score(y_t, y_p),
        "FMI": fowlkes_mallows_score(y_t, y_p),
        "Purity": purity_score(y_t, y_p),
        "ACC": clustering_accuracy(y_t, y_p),
        "Homogeneity": h,
        "Completeness": c,
        "V_Measure": v,
        "n_noise_removed": int((~mask).sum()),
    }


# ---------------------------------------------------------------------------
# 3. Tổng hợp tất cả phương pháp
# ---------------------------------------------------------------------------

def evaluate_all(X: np.ndarray, y_true: np.ndarray,
                 labels_dict: dict) -> pd.DataFrame:
    """
    Tính cả intrinsic và extrinsic cho tất cả phương pháp trong labels_dict.

    Tham số:
        X           : features đã scale
        y_true      : ground-truth labels ⚠️ chỉ dùng cho extrinsic
        labels_dict : { tên -> np.ndarray nhãn cluster }

    Trả về:
        pd.DataFrame với đầy đủ các chỉ số
    """
    rows = []
    for name, labels in labels_dict.items():
        row = {}
        row.update(intrinsic_eval(X, labels, name))
        ext = extrinsic_eval(y_true, labels, name)
        # Loại bỏ key trùng "method"
        ext.pop("method", None)
        row.update(ext)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("method")
    return df.round(4)
