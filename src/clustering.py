"""
clustering.py
-------------
Các thuật toán clustering cho dữ liệu dạng bảng.
Mỗi hàm nhận X (features đã scale) và trả về mảng nhãn cluster.
KHÔNG có tham số nào liên quan đến label thực sự.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import (KMeans, DBSCAN, AgglomerativeClustering,
                              SpectralClustering)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------------
# 1. Tìm số cluster tối ưu (không dùng label)
# ---------------------------------------------------------------------------

def find_optimal_k(X: np.ndarray, k_range=range(2, 11),
                   method: str = "kmeans"):
    """
    Tìm k tối ưu bằng Elbow + Silhouette Score.

    Trả về:
        results : pd.DataFrame  — cột: k, inertia, silhouette, davies_bouldin
        best_k  : int
    """
    records = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        db  = davies_bouldin_score(X, labels)
        records.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": sil,
            "davies_bouldin": db,
        })

    df = pd.DataFrame(records)
    best_k = int(df.loc[df["silhouette"].idxmax(), "k"])
    return df, best_k


def find_optimal_k_gmm(X: np.ndarray, k_range=range(2, 11)):
    """
    Tìm k tối ưu cho GMM bằng BIC + AIC.

    Trả về:
        results : pd.DataFrame  — cột: k, bic, aic
        best_k  : int (theo BIC)
    """
    records = []
    for k in k_range:
        gmm = GaussianMixture(n_components=k, random_state=42, n_init=5)
        gmm.fit(X)
        records.append({
            "k": k,
            "bic": gmm.bic(X),
            "aic": gmm.aic(X),
        })

    df = pd.DataFrame(records)
    best_k = int(df.loc[df["bic"].idxmin(), "k"])
    return df, best_k


# ---------------------------------------------------------------------------
# 2. Các thuật toán clustering
# ---------------------------------------------------------------------------

def run_kmeans(X: np.ndarray, k: int, n_init: int = 10):
    """K-Means tiêu chuẩn."""
    km = KMeans(n_clusters=k, random_state=42, n_init=n_init)
    labels = km.fit_predict(X)
    return labels, km


def run_dbscan(X: np.ndarray, eps: float = 0.5, min_samples: int = 5):
    """
    DBSCAN. Nhãn -1 = noise.
    Heuristic tìm eps: dùng hàm suggest_dbscan_eps().
    """
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = db.fit_predict(X)
    return labels, db


def suggest_dbscan_eps(X: np.ndarray, k: int = 5):
    """
    Tính k-distance để gợi ý giá trị eps cho DBSCAN.
    Trả về mảng khoảng cách đã sort để vẽ elbow.
    """
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    distances, _ = nbrs.kneighbors(X)
    k_distances = np.sort(distances[:, k - 1])
    return k_distances


def run_agglomerative(X: np.ndarray, k: int, linkage: str = "ward"):
    """Hierarchical / Agglomerative Clustering."""
    agg = AgglomerativeClustering(n_clusters=k, linkage=linkage)
    labels = agg.fit_predict(X)
    return labels, agg


def run_gmm(X: np.ndarray, k: int, covariance_type: str = "full"):
    """Gaussian Mixture Model."""
    gmm = GaussianMixture(n_components=k, covariance_type=covariance_type,
                          random_state=42, n_init=5)
    gmm.fit(X)
    labels = gmm.predict(X)
    return labels, gmm


def run_spectral(X: np.ndarray, k: int, affinity: str = "rbf"):
    """Spectral Clustering."""
    sc = SpectralClustering(n_clusters=k, affinity=affinity,
                            random_state=42, n_jobs=-1)
    labels = sc.fit_predict(X)
    return labels, sc


# ---------------------------------------------------------------------------
# 3. Chạy tất cả phương pháp với một lệnh
# ---------------------------------------------------------------------------

def run_all_tabular(X: np.ndarray, k: int):
    """
    Chạy toàn bộ thuật toán với k đã chọn.

    Trả về:
        dict: { tên_phương_pháp -> np.ndarray nhãn cluster }
    """
    results = {}

    results["KMeans"], _ = run_kmeans(X, k)
    results["Agglomerative_Ward"], _ = run_agglomerative(X, k, linkage="ward")
    results["Agglomerative_Complete"], _ = run_agglomerative(X, k, linkage="complete")
    results["Agglomerative_Average"], _ = run_agglomerative(X, k, linkage="average")
    results["GMM_Full"], _ = run_gmm(X, k, covariance_type="full")
    results["GMM_Tied"], _ = run_gmm(X, k, covariance_type="tied")
    results["Spectral_RBF"], _ = run_spectral(X, k, affinity="rbf")

    # DBSCAN: tự động tìm eps từ k-distance
    k_dist = suggest_dbscan_eps(X, k=5)
    # Dùng percentile 90 làm eps gợi ý ban đầu
    eps_auto = float(np.percentile(k_dist, 90))
    results["DBSCAN"], _ = run_dbscan(X, eps=eps_auto, min_samples=5)

    return results
