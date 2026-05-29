# Hướng Dẫn Thực Nghiệm Unsupervised Learning — Clustering

> **Nguyên tắc cốt lõi:** Label **không được sử dụng** trong toàn bộ quá trình tiền xử lý, huấn luyện và tối ưu mô hình. Label chỉ được dùng ở bước cuối để đánh giá chất lượng kết quả clustering.

---

## Mục Lục

1. [Tổng Quan Pipeline](#1-tổng-quan-pipeline)
2. [Bộ Dữ Liệu Đề Xuất](#2-bộ-dữ-liệu-đề-xuất)
3. [Môi Trường & Thư Viện](#3-môi-trường--thư-viện)
4. [Dữ Liệu Dạng Bảng (Tabular)](#4-dữ-liệu-dạng-bảng-tabular)
5. [Dữ Liệu Dạng Chuỗi Thời Gian (Time-Series)](#5-dữ-liệu-dạng-chuỗi-thời-gian-time-series)
6. [Đánh Giá Chất Lượng Clustering](#6-đánh-giá-chất-lượng-clustering)
7. [So Sánh & Tổng Hợp Kết Quả](#7-so-sánh--tổng-hợp-kết-quả)
8. [Checklist Thực Nghiệm](#8-checklist-thực-nghiệm)

---

## 1. Tổng Quan Pipeline

```
Dữ liệu gốc (có label)
        │
        ▼
┌─────────────────────────────────────────┐
│  BƯỚC 1: Tách label ra, lưu riêng       │  ← Không chạm label từ đây trở đi
└─────────────────────────────────────────┘
        │  (chỉ dùng features)
        ▼
┌─────────────────────────────────────────┐
│  BƯỚC 2: Tiền xử lý (EDA, normalize,   │
│  xử lý missing, feature engineering)   │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│  BƯỚC 3: Giảm chiều (tùy chọn)         │
│  PCA / UMAP / t-SNE / Autoencoder       │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│  BƯỚC 4: Clustering                     │
│  Thử nhiều thuật toán, nhiều tham số    │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│  BƯỚC 5: Đánh giá nội tại (Intrinsic)  │  ← Vẫn chưa dùng label
│  Silhouette, Davies-Bouldin, Calinski   │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│  BƯỚC 6: Đánh giá ngoại (Extrinsic)    │  ← Dùng label lần đầu tiên
│  ARI, NMI, FMI, Purity, ACC            │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│  BƯỚC 7: Trực quan hóa & Phân tích     │
│  Cluster profile, confusion-like matrix │
└─────────────────────────────────────────┘
```

---

## 2. Bộ Dữ Liệu Đề Xuất

### 2.1 Dữ Liệu Dạng Bảng

| Dataset | Số mẫu | Số đặc trưng | Số class | Nguồn |
|---------|--------|--------------|----------|-------|
| Iris | 150 | 4 | 3 | `sklearn.datasets` |
| Wine | 178 | 13 | 3 | `sklearn.datasets` |
| Breast Cancer Wisconsin | 569 | 30 | 2 | `sklearn.datasets` |
| Digits | 1797 | 64 | 10 | `sklearn.datasets` |
| Credit Card Fraud | ~284K | 29 | 2 | Kaggle |
| Customer Segmentation | ~8K | 8 | 4 | Kaggle / UCI |

### 2.2 Dữ Liệu Dạng Time-Series

| Dataset | Số mẫu | Độ dài | Số class | Nguồn |
|---------|--------|--------|----------|-------|
| UCR — BasicMotions | 80 | 100 | 4 | [UCR Archive](https://www.timeseriesclassification.com/) |
| UCR — ECG5000 | 5000 | 140 | 5 | UCR Archive |
| UCR — FaceAll | 2250 | 131 | 14 | UCR Archive |
| UCR — ElectricDevices | 16637 | 96 | 7 | UCR Archive |
| UCR — NATOPS | 360 | 51 | 6 | UCR Archive |
| PhysioNet ECG | ~100K | variable | 4 | PhysioNet |

> **Lưu ý:** Sau khi tải dataset, ngay lập tức tách cột label (`y`) ra, chỉ giữ lại features (`X`) để xử lý tiếp.

---

## 3. Môi Trường & Thư Viện

### 3.1 Cài đặt môi trường

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install -r requirements.txt
```

### 3.2 `requirements.txt`

```text
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
scipy>=1.11
matplotlib>=3.7
seaborn>=0.12
plotly>=5.15
umap-learn>=0.5
tslearn>=0.6
sktime>=0.24
aeon>=0.6
fastdtw>=0.3
kneed>=0.8
yellowbrick>=1.5
jupyter
notebook
```

---

## 4. Dữ Liệu Dạng Bảng (Tabular)

### 4.1 Tiền Xử Lý

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# --- Tách label ngay từ đầu ---
X = df.drop(columns=["label"])   # Features
y = df["label"]                   # Label — lưu riêng, KHÔNG dùng cho đến Bước 6

# --- Xử lý missing values ---
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy="median")  # hoặc "mean", "most_frequent"
X_imputed = imputer.fit_transform(X)

# --- Chuẩn hóa ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)
```

### 4.2 Phân Tích Khám Phá (EDA — Không Dùng Label)

```python
# Phân phối từng feature
import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(nrows=..., ncols=..., figsize=(16, 10))
for i, col in enumerate(X.columns):
    sns.histplot(X_scaled[:, i], ax=axes[i//ncols, i%ncols], kde=True)
plt.tight_layout()

# Heatmap tương quan
plt.figure(figsize=(12, 10))
sns.heatmap(pd.DataFrame(X_scaled, columns=X.columns).corr(),
            annot=True, fmt=".2f", cmap="coolwarm")
```

### 4.3 Giảm Chiều (Tùy Chọn)

```python
# --- PCA ---
from sklearn.decomposition import PCA

pca = PCA(n_components=0.95)    # Giữ 95% phương sai
X_pca = pca.fit_transform(X_scaled)

# --- UMAP ---
import umap
reducer = umap.UMAP(n_components=2, random_state=42)
X_umap = reducer.fit_transform(X_scaled)

# --- t-SNE (chỉ dùng để visualize, không dùng để clustering) ---
from sklearn.manifold import TSNE
X_tsne = TSNE(n_components=2, random_state=42).fit_transform(X_scaled)
```

### 4.4 Các Thuật Toán Clustering

#### K-Means

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# --- Tìm K tối ưu bằng Elbow + Silhouette ---
inertias, sil_scores = [], []
K_range = range(2, 15)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

# Vẽ Elbow
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(K_range, inertias, "bo-"); plt.xlabel("K"); plt.title("Elbow")
plt.subplot(1, 2, 2)
plt.plot(K_range, sil_scores, "gs-"); plt.xlabel("K"); plt.title("Silhouette")
plt.tight_layout()

# --- Fit với K tốt nhất ---
best_k = K_range[np.argmax(sil_scores)]
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels_km = km_final.fit_predict(X_scaled)
```

#### DBSCAN

```python
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

# --- Tìm eps bằng k-distance graph ---
k = 5
nbrs = NearestNeighbors(n_neighbors=k).fit(X_scaled)
distances, _ = nbrs.kneighbors(X_scaled)
distances = np.sort(distances[:, k-1])
plt.plot(distances); plt.ylabel("k-distance"); plt.title("k-Distance Graph")

# --- Thử nhiều cặp (eps, min_samples) ---
results = []
for eps in [0.3, 0.5, 0.7, 1.0]:
    for min_s in [3, 5, 10]:
        db = DBSCAN(eps=eps, min_samples=min_s)
        lbl = db.fit_predict(X_scaled)
        n_clusters = len(set(lbl)) - (1 if -1 in lbl else 0)
        noise_ratio = (lbl == -1).mean()
        if n_clusters >= 2:
            sil = silhouette_score(X_scaled[lbl != -1], lbl[lbl != -1])
            results.append({"eps": eps, "min_samples": min_s,
                            "n_clusters": n_clusters,
                            "noise_ratio": noise_ratio,
                            "silhouette": sil})

df_results = pd.DataFrame(results).sort_values("silhouette", ascending=False)
```

#### Hierarchical Clustering (Agglomerative)

```python
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# --- Dendrogram để xác định số cluster ---
Z = linkage(X_scaled, method="ward")
plt.figure(figsize=(14, 6))
dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=45)
plt.title("Dendrogram (Ward Linkage)")

# --- Fit ---
for linkage_method in ["ward", "complete", "average", "single"]:
    agg = AgglomerativeClustering(n_clusters=best_k, linkage=linkage_method)
    labels_agg = agg.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels_agg)
    print(f"Linkage={linkage_method}, Silhouette={sil:.4f}")
```

#### Gaussian Mixture Model (GMM)

```python
from sklearn.mixture import GaussianMixture

bics, aics = [], []
for k in K_range:
    gmm = GaussianMixture(n_components=k, random_state=42, n_init=5)
    gmm.fit(X_scaled)
    bics.append(gmm.bic(X_scaled))
    aics.append(gmm.aic(X_scaled))

best_k_gmm = K_range[np.argmin(bics)]
gmm_final = GaussianMixture(n_components=best_k_gmm, random_state=42)
labels_gmm = gmm_final.fit_predict(X_scaled)
```

#### Spectral Clustering

```python
from sklearn.cluster import SpectralClustering

sc = SpectralClustering(n_clusters=best_k, affinity="rbf",
                        random_state=42, n_jobs=-1)
labels_sc = sc.fit_predict(X_scaled)
```

---

## 5. Dữ Liệu Dạng Chuỗi Thời Gian (Time-Series)

### 5.1 Tải & Tiền Xử Lý

```python
from aeon.datasets import load_classification

# Tải dataset từ UCR (ví dụ ECG5000)
X_ts, y_ts = load_classification("ECG5000", split="train")
# X_ts shape: (n_samples, n_channels, series_length)
# y_ts: label — lưu lại, KHÔNG dùng ngay

# Chuyển về 2D nếu univariate
X_ts_2d = X_ts.squeeze(axis=1)   # (n_samples, series_length)

# --- Chuẩn hóa từng chuỗi ---
from sklearn.preprocessing import StandardScaler
X_ts_norm = np.array([StandardScaler().fit_transform(s.reshape(-1, 1)).flatten()
                      for s in X_ts_2d])

# --- Xử lý độ dài không đều (nếu có) ---
from tslearn.preprocessing import TimeSeriesResampler
# Resample tất cả về cùng độ dài
```

### 5.2 Đặc Trưng Thủ Công (Feature Engineering)

```python
# Trích xuất features thống kê từ time-series
def extract_ts_features(ts):
    return {
        "mean": np.mean(ts),
        "std": np.std(ts),
        "min": np.min(ts),
        "max": np.max(ts),
        "range": np.ptp(ts),
        "skewness": pd.Series(ts).skew(),
        "kurtosis": pd.Series(ts).kurt(),
        "energy": np.sum(ts**2),
        "zcr": np.sum(np.diff(np.sign(ts)) != 0),   # Zero Crossing Rate
    }

X_feat = pd.DataFrame([extract_ts_features(s) for s in X_ts_norm])
X_feat_scaled = StandardScaler().fit_transform(X_feat)
```

### 5.3 Biểu Diễn Đặc Thù Time-Series

```python
# --- SAX (Symbolic Aggregate approXimation) ---
from tslearn.piecewise import SymbolicAggregateApproximation
sax = SymbolicAggregateApproximation(n_segments=10, alphabet_size_avg=4)
X_sax = sax.fit_transform(X_ts_norm.reshape(len(X_ts_norm), -1, 1))

# --- DWT (Discrete Wavelet Transform) ---
import pywt
def dwt_features(ts, wavelet="haar", level=3):
    coeffs = pywt.wavedec(ts, wavelet, level=level)
    return np.hstack([c for c in coeffs])

X_dwt = np.array([dwt_features(s) for s in X_ts_norm])
X_dwt_scaled = StandardScaler().fit_transform(X_dwt)

# --- Autoencoder Embedding (Deep Learning) ---
# Xem phần mở rộng bên dưới
```

### 5.4 Các Thuật Toán Clustering Cho Time-Series

#### K-Means với DTW (Dynamic Time Warping)

```python
from tslearn.clustering import TimeSeriesKMeans

# Euclidean K-Means trên time-series
km_ts_euc = TimeSeriesKMeans(n_clusters=best_k, metric="euclidean",
                              random_state=42)
labels_km_euc = km_ts_euc.fit_predict(X_ts_norm.reshape(len(X_ts_norm), -1, 1))

# DTW K-Means (chậm hơn, chính xác hơn)
km_ts_dtw = TimeSeriesKMeans(n_clusters=best_k, metric="dtw",
                              max_iter=10, random_state=42)
labels_km_dtw = km_ts_dtw.fit_predict(X_ts_norm.reshape(len(X_ts_norm), -1, 1))

# Soft-DTW K-Means
km_ts_sdtw = TimeSeriesKMeans(n_clusters=best_k, metric="softdtw",
                               max_iter=10, random_state=42)
labels_km_sdtw = km_ts_sdtw.fit_predict(X_ts_norm.reshape(len(X_ts_norm), -1, 1))
```

#### K-Shape

```python
from tslearn.clustering import KShape

ks = KShape(n_clusters=best_k, random_state=42)
labels_kshape = ks.fit_predict(X_ts_norm.reshape(len(X_ts_norm), -1, 1))
```

#### Hierarchical với DTW Distance Matrix

```python
from tslearn.metrics import cdist_dtw
from sklearn.cluster import AgglomerativeClustering

# Tính ma trận khoảng cách DTW (tốn thời gian)
D_dtw = cdist_dtw(X_ts_norm.reshape(len(X_ts_norm), -1, 1))

agg_dtw = AgglomerativeClustering(n_clusters=best_k, metric="precomputed",
                                   linkage="average")
labels_agg_dtw = agg_dtw.fit_predict(D_dtw)
```

#### GMM trên Feature Space

```python
# Dùng X_feat_scaled hoặc X_dwt_scaled
gmm_ts = GaussianMixture(n_components=best_k, random_state=42)
labels_gmm_ts = gmm_ts.fit_predict(X_feat_scaled)
```

#### HDBSCAN

```python
import hdbscan

hdb = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5,
                       metric="euclidean")   # hoặc metric="precomputed" + D_dtw
labels_hdb = hdb.fit_predict(X_feat_scaled)
```

---

## 6. Đánh Giá Chất Lượng Clustering

### 6.1 Đánh Giá Nội Tại (Intrinsic) — Không Dùng Label

| Chỉ số | Hàm sklearn | Tốt khi |
|--------|-------------|---------|
| Silhouette Score | `silhouette_score(X, labels)` | Cao (gần 1) |
| Davies-Bouldin Index | `davies_bouldin_score(X, labels)` | Thấp (gần 0) |
| Calinski-Harabasz Index | `calinski_harabasz_score(X, labels)` | Cao |

```python
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score)

def intrinsic_eval(X, labels, name=""):
    if len(set(labels)) < 2:
        return {}
    return {
        "method": name,
        "n_clusters": len(set(labels)) - (1 if -1 in labels else 0),
        "silhouette": silhouette_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "calinski_harabasz": calinski_harabasz_score(X, labels),
    }
```

### 6.2 Đánh Giá Ngoại (Extrinsic) — Dùng Label (Bước Cuối)

```python
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             fowlkes_mallows_score, homogeneity_completeness_v_measure)
from scipy.optimize import linear_sum_assignment

def purity_score(y_true, y_pred):
    """Tính Purity của clustering."""
    contingency = pd.crosstab(y_pred, y_true).values
    return contingency.max(axis=1).sum() / len(y_true)

def clustering_accuracy(y_true, y_pred):
    """Hungarian algorithm để tính ACC."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    D = max(y_pred.max(), y_true.max()) + 1
    cost = np.zeros((D, D), dtype=int)
    for i in range(len(y_pred)):
        cost[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-cost)
    return cost[row_ind, col_ind].sum() / len(y_pred)

def extrinsic_eval(y_true, y_pred, name=""):
    h, c, v = homogeneity_completeness_v_measure(y_true, y_pred)
    return {
        "method": name,
        "ARI": adjusted_rand_score(y_true, y_pred),
        "NMI": normalized_mutual_info_score(y_true, y_pred),
        "FMI": fowlkes_mallows_score(y_true, y_pred),
        "Purity": purity_score(y_true, y_pred),
        "ACC": clustering_accuracy(y_true, y_pred),
        "Homogeneity": h,
        "Completeness": c,
        "V-Measure": v,
    }
```

### 6.3 Giải Thích Các Chỉ Số

| Chỉ số | Khoảng giá trị | Ý nghĩa |
|--------|----------------|---------|
| **ARI** (Adjusted Rand Index) | [-1, 1] | 1 = hoàn hảo, 0 = ngẫu nhiên |
| **NMI** (Normalized Mutual Info) | [0, 1] | 1 = hoàn hảo |
| **FMI** (Fowlkes-Mallows) | [0, 1] | 1 = hoàn hảo |
| **Purity** | [0, 1] | Tỷ lệ mẫu được gán đúng class |
| **ACC** | [0, 1] | Độ chính xác sau Hungarian matching |
| **Homogeneity** | [0, 1] | Mỗi cluster chỉ chứa 1 class |
| **Completeness** | [0, 1] | Mỗi class chỉ nằm trong 1 cluster |
| **V-Measure** | [0, 1] | F1 của Homogeneity & Completeness |

---

## 7. So Sánh & Tổng Hợp Kết Quả

### 7.1 Bảng Kết Quả Tổng Hợp

```python
import pandas as pd

# Thu thập kết quả tất cả phương pháp
all_results = []

methods = {
    "KMeans": labels_km,
    "DBSCAN": labels_db,
    "Agglomerative": labels_agg,
    "GMM": labels_gmm,
    "Spectral": labels_sc,
    # Time-series
    "KMeans-DTW": labels_km_dtw,
    "KShape": labels_kshape,
}

for name, pred_labels in methods.items():
    # Chỉ đánh giá nội tại trên các mẫu không phải noise
    mask = pred_labels != -1
    row = intrinsic_eval(X_scaled[mask], pred_labels[mask], name)
    row.update(extrinsic_eval(y[mask], pred_labels[mask], name))
    all_results.append(row)

df_summary = pd.DataFrame(all_results).set_index("method")
df_summary = df_summary.round(4)
print(df_summary.to_string())
df_summary.to_csv("results/clustering_results.csv")
```

### 7.2 Trực Quan Hóa

```python
# --- Scatter plot 2D (PCA/UMAP) ---
fig, axes = plt.subplots(2, len(methods), figsize=(5*len(methods), 10))

for i, (name, pred_labels) in enumerate(methods.items()):
    axes[0, i].scatter(X_pca[:, 0], X_pca[:, 1],
                       c=pred_labels, cmap="tab10", s=5, alpha=0.7)
    axes[0, i].set_title(f"{name} (Pred)")

    axes[1, i].scatter(X_pca[:, 0], X_pca[:, 1],
                       c=y, cmap="tab10", s=5, alpha=0.7)
    axes[1, i].set_title(f"Ground Truth")

plt.tight_layout()
plt.savefig("results/cluster_comparison.png", dpi=150)

# --- Heatmap so sánh kết quả ---
metrics = ["silhouette", "ARI", "NMI", "Purity", "ACC"]
plt.figure(figsize=(10, 6))
sns.heatmap(df_summary[metrics], annot=True, fmt=".3f",
            cmap="YlOrRd", linewidths=0.5)
plt.title("Clustering Methods Comparison")
plt.tight_layout()
plt.savefig("results/metrics_heatmap.png", dpi=150)

# --- Confusion-like matrix (cluster vs true label) ---
from sklearn.metrics import confusion_matrix

def plot_cluster_label_matrix(y_true, y_pred, title=""):
    cm = pd.crosstab(pd.Series(y_pred, name="Cluster"),
                     pd.Series(y_true, name="True Label"))
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Cluster vs True Label — {title}")
    plt.tight_layout()
```

### 7.3 Phân Tích Cluster Profile

```python
# Thêm label cluster vào dataframe
X_df = pd.DataFrame(X_scaled, columns=X.columns)
X_df["cluster"] = labels_km   # thay bằng phương pháp tốt nhất

# Thống kê từng cluster
cluster_profile = X_df.groupby("cluster").agg(["mean", "std"]).round(3)
print(cluster_profile)

# Radar chart cho cluster profile
from matplotlib.patches import FancyArrowPatch
# ... (vẽ radar chart theo số features)
```

---

## 8. Checklist Thực Nghiệm

### Trước khi bắt đầu
- [ ] Tải dataset và tách label ra lưu riêng (`y_true`)
- [ ] Kiểm tra shape, dtype, missing values
- [ ] Chuẩn hóa features
- [ ] Tạo thư mục `results/` để lưu output

### Trong quá trình thực nghiệm (KHÔNG dùng label)
- [ ] EDA: phân phối, correlation, outlier
- [ ] Thử ít nhất 2 phương pháp giảm chiều
- [ ] Thử ít nhất 4 thuật toán clustering
- [ ] Với mỗi thuật toán: thử ít nhất 3 bộ hyperparameter khác nhau
- [ ] Chọn hyperparameter tốt nhất bằng Silhouette / BIC / Davies-Bouldin
- [ ] Ghi lại mọi kết quả intrinsic metrics

### Đánh giá cuối (Dùng label)
- [ ] Tính ARI, NMI, FMI, Purity, ACC cho từng phương pháp
- [ ] Vẽ cluster vs. true label matrix
- [ ] So sánh tất cả phương pháp trong 1 bảng tổng hợp
- [ ] Phân tích: phương pháp nào tốt nhất theo intrinsic? Có khớp với extrinsic không?
- [ ] Phân tích cluster profile để hiểu ý nghĩa từng cluster

### Câu hỏi cần trả lời khi viết báo cáo
1. Intrinsic metrics có dự đoán tốt chất lượng thực sự (extrinsic) không?
2. Phương pháp nào phù hợp nhất với từng loại dữ liệu?
3. Số cluster tối ưu theo unsupervised metrics có khớp với số class thực sự không?
4. Khi dùng raw features vs. reduced features, clustering thay đổi như thế nào?

---

## Phụ Lục: Cấu Trúc Thư Mục Dự Án

```
unsupervised-learning-clustering/
├── GUIDE.md                          # File này
├── requirements.txt
├── data/
│   ├── tabular/                      # CSV files
│   └── timeseries/                   # UCR datasets
├── notebooks/
│   ├── 01_tabular_eda.ipynb
│   ├── 02_tabular_clustering.ipynb
│   ├── 03_timeseries_eda.ipynb
│   ├── 04_timeseries_clustering.ipynb
│   └── 05_evaluation_comparison.ipynb
├── src/
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── evaluation.py
│   └── visualization.py
└── results/
    ├── clustering_results.csv
    ├── cluster_comparison.png
    └── metrics_heatmap.png
```
