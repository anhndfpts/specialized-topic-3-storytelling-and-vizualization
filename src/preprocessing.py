"""
preprocessing.py
----------------
Tải dữ liệu và tiền xử lý.
NGUYÊN TẮC: Hàm load_* luôn trả về (X, y) riêng biệt.
            Chỉ X được đưa vào pipeline; y được giữ lại đến bước đánh giá cuối.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from scipy import stats as sp_stats
from scipy.fft import fft as scipy_fft
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# ---------------------------------------------------------------------------
# 1. Tải dữ liệu
# ---------------------------------------------------------------------------

def load_iris_data():
    """
    Tải Iris dataset từ sklearn.
    Trả về:
        X : pd.DataFrame  — features (4 cột), KHÔNG chứa label
        y : pd.Series     — ground-truth label (int 0/1/2)
        feature_names : list[str]
        target_names  : list[str]
    """
    raw = load_iris(as_frame=True)
    X = raw.data.copy()
    y = raw.target.copy()
    return X, y, list(raw.feature_names), list(raw.target_names)


def load_wine_data():
    """
    Tải Wine dataset từ sklearn (178 mẫu, 13 features, 3 classes).
    Trả về:
        X : pd.DataFrame  — features (13 cột), KHÔNG chứa label
        y : pd.Series     — ground-truth label (int 0/1/2)
        feature_names : list[str]
        target_names  : list[str]
    """
    raw = load_wine(as_frame=True)
    X = raw.data.copy()
    y = raw.target.copy()
    return X, y, list(raw.feature_names), list(raw.target_names)


def load_breast_cancer_data():
    """
    Tải Breast Cancer Wisconsin dataset từ sklearn (569 mẫu, 30 features, 2 classes).
    Trả về:
        X : pd.DataFrame  — features (30 cột), KHÔNG chứa label
        y : pd.Series     — ground-truth label (0=malignant, 1=benign)
        feature_names : list[str]
        target_names  : list[str]
    """
    raw = load_breast_cancer(as_frame=True)
    X = raw.data.copy()
    y = raw.target.copy()
    return X, y, list(raw.feature_names), list(raw.target_names)


def load_digits_data():
    """
    Tải Digits dataset từ sklearn (1797 mẫu, 64 features, 10 classes).
    Mỗi mẫu là ảnh chữ số viết tay 8×8 pixel, giá trị 0–16.
    Trả về:
        X : pd.DataFrame  — features (64 cột pixel_0_0…pixel_7_7), KHÔNG chứa label
        y : pd.Series     — ground-truth label (int 0–9)
        feature_names : list[str]
        target_names  : list[str]
    """
    raw = load_digits(as_frame=True)
    X = raw.data.copy()
    y = raw.target.copy()
    return X, y, list(raw.feature_names), [str(i) for i in range(10)]


# ---------------------------------------------------------------------------
# Time Series datasets
# ---------------------------------------------------------------------------

def load_basic_motions_data():
    """
    Tải BasicMotions dataset với 3 tầng fallback:
      1. tslearn UCR_UEA_datasets (cache local sau lần đầu)
      2. aeon built-in loader (pip install aeon)
      3. Download thủ công từ URL dự phòng qua requests

    Multivariate time series: 80 mẫu, 6 kênh (acc x/y/z + gyro x/y/z),
    100 timesteps, 4 classes (badminton, running, standing, walking).

    Trả về:
        X_ts          : np.ndarray (80, 100, 6)
        y             : np.ndarray (80,)
        channel_names : list[str]
        target_names  : list[str]
    """
    import sys as _sys, io as _io
    from sklearn.preprocessing import LabelEncoder

    X_ts, y_raw = None, None

    # ── Attempt 1: aeon bundled dataset (KHÔNG cần internet) ─────────────────
    # aeon 1.x ships BasicMotions .ts files inside the package — no download
    try:
        from aeon.datasets import load_basic_motions as _load_bm
        X_tr, y_tr = _load_bm(split='train', return_type='numpy3d')
        X_te, y_te = _load_bm(split='test',  return_type='numpy3d')
        # aeon format: (n, D, T)  →  tslearn format: (n, T, D)
        X_ts  = np.concatenate([X_tr, X_te], axis=0).transpose(0, 2, 1)
        y_raw = np.concatenate([y_tr, y_te], axis=0)
    except Exception:
        pass

    # ── Attempt 2: tslearn (cần internet; redirect stderr để tránh lộ 401) ───
    if X_ts is None:
        _saved_stderr = _sys.stderr
        _sys.stderr   = _io.StringIO()   # mute tslearn's download error output
        try:
            from tslearn.datasets import UCR_UEA_datasets
            _loader = UCR_UEA_datasets()
            X_tr, y_tr, X_te, y_te = _loader.load_dataset('BasicMotions')
            X_ts  = np.concatenate([X_tr, X_te], axis=0)
            y_raw = np.concatenate([y_tr, y_te], axis=0)
        except Exception:
            pass
        finally:
            _sys.stderr = _saved_stderr  # luôn khôi phục stderr

    # ── Attempt 3: Manual download với requests ───────────────────────────────
    if X_ts is None:
        try:
            import io, zipfile, os, requests
            from tslearn.datasets import UCR_UEA_datasets
            _loader    = UCR_UEA_datasets()
            target_dir = os.path.join(_loader.cache_path, 'BasicMotions')
            os.makedirs(target_dir, exist_ok=True)
            for url in [
                "https://timeseriesclassification.com/Downloads/BasicMotions.zip",
                "http://www.timeseriesclassification.com/Downloads/BasicMotions.zip",
            ]:
                try:
                    r = requests.get(url, timeout=60, verify=False)
                    r.raise_for_status()
                    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                        zf.extractall(target_dir)
                    X_tr, y_tr, X_te, y_te = _loader.load_dataset('BasicMotions')
                    X_ts  = np.concatenate([X_tr, X_te], axis=0)
                    y_raw = np.concatenate([y_tr, y_te], axis=0)
                    break
                except Exception:
                    continue
        except Exception:
            pass

    if X_ts is None:
        raise RuntimeError(
            "Không thể tải BasicMotions dataset.\n"
            "Chạy: pip install aeon   # có bundled dataset, không cần internet"
        )

    le           = LabelEncoder()
    y            = le.fit_transform(y_raw)
    target_names = list(le.classes_)
    channel_names = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
    return X_ts, y, channel_names, target_names


def normalize_time_series(X_ts: np.ndarray):
    """
    Z-normalize từng chuỗi thời gian độc lập (per-sample, per-channel).
    Cần cho DTW-based clustering (kShape, TimeSeriesKMeans).

    Tham số:
        X_ts : np.ndarray (n_samples, n_timesteps, n_channels)

    Trả về:
        X_norm : np.ndarray — đã chuẩn hóa
        scaler : fitted TimeSeriesScalerMeanVariance
    """
    try:
        from tslearn.preprocessing import TimeSeriesScalerMeanVariance
    except ImportError:
        raise ImportError("Cài tslearn: pip install tslearn")

    scaler = TimeSeriesScalerMeanVariance()
    X_norm = scaler.fit_transform(X_ts)
    return X_norm, scaler


def extract_ts_features(X_ts: np.ndarray, channel_names: list) -> pd.DataFrame:
    """
    Trích xuất đặc trưng thống kê + tần số từ time series đa chiều.
    11 features × n_channels → tabular DataFrame để dùng với clustering truyền thống.

    Features mỗi kênh: mean, std, min, max, range, rms, skew, kurtosis,
                       autocorr_lag1, dominant_freq, spectral_energy

    Tham số:
        X_ts         : np.ndarray (n_samples, n_timesteps, n_channels)
        channel_names: list[str] — tên các kênh

    Trả về:
        df_features  : pd.DataFrame (n_samples, n_channels × 11)
    """
    n_samples, n_timesteps, n_channels = X_ts.shape
    rows = []

    for i in range(n_samples):
        row = {}
        for j, ch in enumerate(channel_names):
            s = X_ts[i, :, j]

            # Time-domain features
            row[f'{ch}_mean']      = float(np.mean(s))
            row[f'{ch}_std']       = float(np.std(s))
            row[f'{ch}_min']       = float(np.min(s))
            row[f'{ch}_max']       = float(np.max(s))
            row[f'{ch}_range']     = float(np.ptp(s))
            row[f'{ch}_rms']       = float(np.sqrt(np.mean(s ** 2)))
            row[f'{ch}_skew']      = float(sp_stats.skew(s))
            row[f'{ch}_kurtosis']  = float(sp_stats.kurtosis(s))

            s_series = pd.Series(s)
            row[f'{ch}_autocorr1'] = float(s_series.autocorr(lag=1)) \
                                     if len(s) > 2 else 0.0

            # Frequency-domain features
            fft_vals = np.abs(scipy_fft(s))[: n_timesteps // 2]
            freqs    = np.linspace(0.0, 0.5, len(fft_vals))
            # skip DC (index 0) for dominant frequency
            dom_idx  = int(np.argmax(fft_vals[1:]) + 1)
            row[f'{ch}_dom_freq']        = float(freqs[dom_idx])
            row[f'{ch}_spectral_energy'] = float(np.sum(fft_vals ** 2) / len(fft_vals))

        rows.append(row)

    return pd.DataFrame(rows)
# ---------------------------------------------------------------------------

def preprocess(X: pd.DataFrame, scaler_type: str = "standard"):
    """
    Impute missing values (median) + chuẩn hóa.

    Tham số:
        X           : DataFrame gốc
        scaler_type : "standard" | "minmax"

    Trả về:
        X_scaled : np.ndarray  — đã scale
        scaler   : fitted scaler object
    """
    # Impute
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    # Scale
    if scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X_imputed)
    return X_scaled, scaler


# ---------------------------------------------------------------------------
# 3. Giảm chiều
# ---------------------------------------------------------------------------

def reduce_pca(X_scaled: np.ndarray, n_components: int = 2):
    """PCA — dùng cho clustering và trực quan hóa."""
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_
    return X_pca, pca, explained


def reduce_tsne(X_scaled: np.ndarray, n_components: int = 2, perplexity: float = 30.0):
    """t-SNE — CHỈ dùng để trực quan hóa, KHÔNG dùng để clustering."""
    tsne = TSNE(n_components=n_components, perplexity=perplexity,
                random_state=42, init="pca", learning_rate="auto")
    X_tsne = tsne.fit_transform(X_scaled)
    return X_tsne


def reduce_umap(X_scaled: np.ndarray, n_components: int = 2,
                n_neighbors: int = 15, min_dist: float = 0.1):
    """UMAP — dùng cho clustering và trực quan hóa."""
    try:
        import umap
        reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors,
                            min_dist=min_dist, random_state=42)
        X_umap = reducer.fit_transform(X_scaled)
        return X_umap, reducer
    except ImportError:
        raise ImportError("Cài umap-learn: pip install umap-learn")
