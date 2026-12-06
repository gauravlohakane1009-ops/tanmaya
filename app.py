"""
Customer Segmentation Using Eigenvalues and Eigenvectors
======================================================
Flask backend implementing the complete Linear Algebra & Machine Learning
pipeline for an Engineering Mathematics demonstration:
1. Synthetic Dataset Generation & CSV Validation
2. Data Standardization: Z = (X - Mean) / Standard Deviation
3. Covariance Matrix Calculation: C = (1/n) Z^T Z
4. Eigenvalues & Eigenvectors via numpy.linalg.eigh()
5. Principal Component Analysis (PCA) via scikit-learn
6. K-Means Clustering (k = 3) & Customer Segment Summary
"""

import base64
import io
import os
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, jsonify, render_template, request, send_file
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend for server-side chart rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

app = Flask(__name__)

# Directory and default dataset file path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
DEFAULT_CSV_PATH = os.path.join(DATASET_DIR, "customers.csv")

# Standard feature columns used across the mathematical pipeline
FEATURE_COLUMNS = [
    "Annual Spend (₹)",
    "Visits Per Month",
    "Average Basket Value (₹)",
]
ID_COLUMN = "Customer ID"

# Presentation reference results (from Engineering Mathematics PPT)
# Kept strictly separate from live computed values for educational comparison.
PPT_REFERENCE_RESULTS = {
    "eigenvalues": [2.84, 0.16, 0.06],
    "explained_variance_pct": {
        "PC1": 93.0,
        "PC2": 5.1,
        "PC3": 1.9,
    },
    "cumulative_variance_pct": {
        "PC1": 93.0,
        "PC2": 98.1,
        "PC3": 100.0,
    },
    "segments": [
        {
            "tier": "LOW-VALUE CUSTOMERS",
            "count": 20,
            "avg_spend_display": "₹20.2k",
            "avg_visits_display": "2.6",
            "recommendation": "Discount Coupons",
            "theme": "low",
        },
        {
            "tier": "MEDIUM-VALUE CUSTOMERS",
            "count": 20,
            "avg_spend_display": "₹44.4k",
            "avg_visits_display": "8.3",
            "recommendation": "Loyalty Points",
            "theme": "medium",
        },
        {
            "tier": "HIGH-VALUE CUSTOMERS",
            "count": 20,
            "avg_spend_display": "₹70.9k",
            "avg_visits_display": "13.7",
            "recommendation": "VIP Offers",
            "theme": "high",
        },
    ],
}

# In-memory state holding the currently active customer dataset
# Initialized on startup from dataset/customers.csv (or generated if missing).
CURRENT_DATASET: Optional[pd.DataFrame] = None
IS_SYNTHETIC_DATASET: bool = True


# ---------------------------------------------------------------------------
# 1. Dataset Generation & Management
# ---------------------------------------------------------------------------

def generate_synthetic_dataset(n_customers: int = 60, seed: Optional[int] = 42) -> pd.DataFrame:
    """
    Generate a synthetic dataset of customers with 3 correlated features:
    - Annual Spend (₹)
    - Visits Per Month
    - Average Basket Value (₹)

    Creates three balanced customer tiers (Low, Medium, High value) with
    realistic variation so PCA and K-Means reveal clear linear-algebraic structure.
    """
    rng = np.random.default_rng(seed)

    # Split total customers evenly across 3 synthetic groups
    n_low = n_customers // 3
    n_med = n_customers // 3
    n_high = n_customers - n_low - n_med

    def _make_group(count: int, spend_mean: float, spend_std: float,
                    visits_mean: float, visits_std: float,
                    basket_mean: float, basket_std: float) -> np.ndarray:
        # Use a shared latent factor plus mild independent variation so features
        # correlate strongly (PC1 ~92-94%) while retaining visible PC2 spread.
        latent = rng.normal(0.0, 1.0, size=count)
        spend = spend_mean + spend_std * (0.75 * latent + 0.65 * rng.normal(0.0, 1.0, count))
        visits = visits_mean + visits_std * (0.70 * latent + 0.70 * rng.normal(0.0, 1.0, count))
        basket = basket_mean + basket_std * (0.60 * latent + 0.80 * rng.normal(0.0, 1.0, count))

        spend = np.clip(np.round(spend, 0), 5000, 150000)
        visits = np.clip(np.round(visits, 1), 1.0, 30.0)
        basket = np.clip(np.round(basket, 0), 200, 5000)
        return np.column_stack([spend, visits, basket])

    low_group = _make_group(n_low, 20200, 3600, 2.6, 0.9, 650, 170)
    med_group = _make_group(n_med, 44400, 5200, 8.3, 1.4, 1200, 260)
    high_group = _make_group(n_high, 70900, 5800, 13.7, 1.6, 1850, 340)

    combined = np.vstack([low_group, med_group, high_group])

    # Shuffle rows so the dataset looks natural in the data table
    indices = np.arange(n_customers)
    rng.shuffle(indices)
    combined = combined[indices]

    customer_ids = [f"C{idx + 1:03d}" for idx in range(n_customers)]

    df = pd.DataFrame({
        ID_COLUMN: customer_ids,
        "Annual Spend (₹)": combined[:, 0].astype(int),
        "Visits Per Month": np.round(combined[:, 1], 1),
        "Average Basket Value (₹)": combined[:, 2].astype(int),
    })
    return df


def _match_csv_columns(df: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Validate and normalize an uploaded CSV DataFrame so it contains the 3
    required numeric customer features (and optional Customer ID).
    """
    if df.empty or len(df) < 3:
        return None, "CSV must contain at least 3 customer rows for PCA and 3-cluster K-Means."

    # Normalize column names for flexible matching
    col_map: Dict[str, str] = {}
    normalized = {str(c).strip().lower(): c for c in df.columns}

    aliases = {
        "Annual Spend (₹)": ["annual spend (₹)", "annual spend", "annual_spend", "spend", "annual spend (inr)"],
        "Visits Per Month": ["visits per month", "visits_per_month", "visits", "monthly visits", "visits/month"],
        "Average Basket Value (₹)": ["average basket value (₹)", "average basket value", "avg_basket_value", "basket value", "average_basket_value", "avg basket"],
    }

    for target_col, candidates in aliases.items():
        matched = None
        for cand in candidates:
            if cand in normalized:
                matched = normalized[cand]
                break
        if matched is None:
            return None, (
                f"Missing required column for '{target_col}'. "
                f"Expected headers: Annual Spend (₹), Visits Per Month, Average Basket Value (₹)."
            )
        col_map[target_col] = matched

    # Match or generate Customer ID
    id_candidates = ["customer id", "customer_id", "id", "cust_id"]
    matched_id = next((normalized[c] for c in id_candidates if c in normalized), None)

    clean_df = pd.DataFrame()
    if matched_id is not None:
        clean_df[ID_COLUMN] = df[matched_id].astype(str).str.strip()
    else:
        clean_df[ID_COLUMN] = [f"C{i + 1:03d}" for i in range(len(df))]

    for target_col, source_col in col_map.items():
        series = pd.to_numeric(df[source_col], errors="coerce")
        if series.isna().any():
            return None, f"Column '{source_col}' contains non-numeric or missing values."
        if not np.isfinite(series.to_numpy()).all():
            return None, f"Column '{source_col}' contains infinite values."
        clean_df[target_col] = series

    # Ensure non-zero variance in each feature so standardization does not divide by zero
    for col in FEATURE_COLUMNS:
        if float(clean_df[col].std(ddof=0)) == 0.0:
            return None, f"Feature '{col}' has zero variance (all values are identical), so standardization is undefined."

    return clean_df, None


def get_active_dataset() -> pd.DataFrame:
    """Return the active DataFrame, loading or creating dataset/customers.csv if needed."""
    global CURRENT_DATASET, IS_SYNTHETIC_DATASET
    if CURRENT_DATASET is None:
        os.makedirs(DATASET_DIR, exist_ok=True)
        if os.path.exists(DEFAULT_CSV_PATH):
            raw_df = pd.read_csv(DEFAULT_CSV_PATH)
            parsed, err = _match_csv_columns(raw_df)
            if parsed is not None:
                CURRENT_DATASET = parsed
                IS_SYNTHETIC_DATASET = True
                return CURRENT_DATASET
        # Generate default synthetic dataset and persist to dataset/customers.csv
        CURRENT_DATASET = generate_synthetic_dataset(n_customers=60, seed=42)
        CURRENT_DATASET.to_csv(DEFAULT_CSV_PATH, index=False, encoding="utf-8-sig")
        IS_SYNTHETIC_DATASET = True
    return CURRENT_DATASET


def dataframe_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert DataFrame rows into clean JSON-serializable dictionaries."""
    records = []
    for _, row in df.iterrows():
        records.append({
            "customer_id": str(row[ID_COLUMN]),
            "annual_spend": round(float(row["Annual Spend (₹)"]), 2),
            "visits_per_month": round(float(row["Visits Per Month"]), 2),
            "avg_basket_value": round(float(row["Average Basket Value (₹)"]), 2),
        })
    return records


# ---------------------------------------------------------------------------
# 2. Standardization: Z = (X - Mean) / Standard Deviation
# ---------------------------------------------------------------------------

def standardize_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Standardize the 3 numeric features using Z = (X - μ) / σ (population std, ddof=0).
    Using ddof=0 aligns directly with C = (1/n) Z^T Z so diagonal entries equal 1.0.
    """
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0, ddof=0)
    Z = (X - means) / stds

    standardized_records = []
    for idx, cid in enumerate(df[ID_COLUMN]):
        standardized_records.append({
            "customer_id": str(cid),
            "z_spend": round(float(Z[idx, 0]), 4),
            "z_visits": round(float(Z[idx, 1]), 4),
            "z_basket": round(float(Z[idx, 2]), 4),
        })

    feature_stats = []
    for i, col in enumerate(FEATURE_COLUMNS):
        feature_stats.append({
            "feature": col,
            "mean": round(float(means[i]), 3),
            "std": round(float(stds[i]), 3),
        })

    return {
        "Z": Z,
        "feature_stats": feature_stats,
        "original_records": dataframe_to_records(df),
        "standardized_records": standardized_records,
        "n_samples": int(X.shape[0]),
    }


# ---------------------------------------------------------------------------
# 3. Covariance Matrix Calculation: C = (1/n) Z^T Z
# ---------------------------------------------------------------------------

def calculate_covariance_matrix(Z: np.ndarray) -> Dict[str, Any]:
    """
    Compute the 3x3 covariance matrix of standardized data using C = (1/n) Z^T Z.
    Because Z is standardized, C is symmetric and equals the correlation matrix.
    """
    n = Z.shape[0]
    cov_matrix = (Z.T @ Z) / n
    is_symmetric = bool(np.allclose(cov_matrix, cov_matrix.T, atol=1e-10))

    matrix_rows = [[round(float(val), 4) for val in row] for row in cov_matrix]

    # Build human-readable pair interpretations for the UI
    pairs = [
        ("Annual Spend", "Visits Per Month", float(cov_matrix[0, 1])),
        ("Annual Spend", "Average Basket Value", float(cov_matrix[0, 2])),
        ("Visits Per Month", "Average Basket Value", float(cov_matrix[1, 2])),
    ]
    pair_insights = []
    for f1, f2, val in pairs:
        if val > 0.7:
            relation = "Strong positive relationship (both increase together)"
        elif val > 0.2:
            relation = "Moderate positive relationship"
        elif val < -0.2:
            relation = "Negative relationship (move in opposite directions)"
        else:
            relation = "Weak linear relationship"
        pair_insights.append({
            "pair": f"{f1} & {f2}",
            "value": round(val, 4),
            "interpretation": relation,
        })

    return {
        "cov_matrix": cov_matrix,
        "matrix": matrix_rows,
        "labels": ["Annual Spend", "Visits / Month", "Avg Basket"],
        "is_symmetric": is_symmetric,
        "trace": round(float(np.trace(cov_matrix)), 4),
        "pair_insights": pair_insights,
    }


# ---------------------------------------------------------------------------
# 4. Eigenvalues and Eigenvectors: numpy.linalg.eigh()
# ---------------------------------------------------------------------------

def calculate_eigen(cov_matrix: np.ndarray) -> Dict[str, Any]:
    """
    Compute eigenvalues and eigenvectors of the symmetric covariance matrix
    using numpy.linalg.eigh(), then sort in descending order.
    """
    eigenvalues_raw, eigenvectors_raw = np.linalg.eigh(cov_matrix)

    # Sort descending: λ1 >= λ2 >= λ3
    desc_idx = np.argsort(eigenvalues_raw)[::-1]
    eigenvalues = eigenvalues_raw[desc_idx]
    eigenvectors = eigenvectors_raw[:, desc_idx]

    # Deterministic sign convention: make largest-magnitude entry in each column positive
    for j in range(eigenvectors.shape[1]):
        max_abs_idx = int(np.argmax(np.abs(eigenvectors[:, j])))
        if eigenvectors[max_abs_idx, j] < 0:
            eigenvectors[:, j] *= -1

    total_var = float(np.sum(eigenvalues))
    variance_pct = [(float(lam) / total_var) * 100.0 for lam in eigenvalues]
    cumulative_pct = np.cumsum(variance_pct).tolist()

    eigen_details = []
    for i in range(len(eigenvalues)):
        vec = eigenvectors[:, i]
        eigen_details.append({
            "index": i + 1,
            "symbol": f"λ{i + 1}",
            "pc_label": f"PC{i + 1}",
            "eigenvalue": round(float(eigenvalues[i]), 4),
            "variance_pct": round(variance_pct[i], 2),
            "cumulative_pct": round(cumulative_pct[i], 2),
            "eigenvector": [round(float(v), 4) for v in vec],
            "interpretation": _interpret_eigenvector(i + 1, variance_pct[i], vec),
        })

    return {
        "eigenvalues": [round(float(v), 4) for v in eigenvalues],
        "eigenvectors": [[round(float(v), 4) for v in row] for row in eigenvectors],
        "eigen_details": eigen_details,
        "eigenvectors_np": eigenvectors,
        "eigenvalues_np": eigenvalues,
    }


def _interpret_eigenvector(rank: int, pct: float, vec: np.ndarray) -> str:
    """Create a plain-English explanation for an eigenvalue/eigenvector pair."""
    if rank == 1:
        return (
            f"Captures {pct:.1f}% of total variance — represents the primary overall "
            f"customer value axis combining Spend ({vec[0]:+.2f}), Visits ({vec[1]:+.2f}), "
            f"and Basket Value ({vec[2]:+.2f})."
        )
    if rank == 2:
        return (
            f"Captures {pct:.1f}% of variance — orthogonal to PC1, distinguishing subtle "
            f"contrasts between shopping frequency and basket size."
        )
    return (
        f"Captures {pct:.1f}% of variance — residual variation perpendicular to the main "
        f"2D customer plane (safe to drop during 2D reduction)."
    )


# ---------------------------------------------------------------------------
# 5. Principal Component Analysis (PCA)
# ---------------------------------------------------------------------------

def apply_pca(Z: np.ndarray) -> Dict[str, Any]:
    """
    Apply Scikit-learn PCA to examine all 3 components and project the
    standardized 3D customer features onto the top 2 principal components (PC1, PC2).
    """
    pca_full = PCA(n_components=3)
    pcs_full = pca_full.fit_transform(Z)

    # Align PCA component signs with our deterministic eigenvectors if needed
    for j in range(3):
        max_abs_idx = int(np.argmax(np.abs(pca_full.components_[j])))
        if pca_full.components_[j, max_abs_idx] < 0:
            pca_full.components_[j] *= -1
            pcs_full[:, j] *= -1

    explained_pct = [round(float(r * 100.0), 2) for r in pca_full.explained_variance_ratio_]
    cumulative_pct = [round(float(c * 100.0), 2) for c in np.cumsum(pca_full.explained_variance_ratio_)]

    # Keep 2D projection (PC1, PC2)
    pca_2d = pcs_full[:, :2]

    components_summary = [
        {
            "component": f"PC{i + 1}",
            "variance_pct": explained_pct[i],
            "cumulative_pct": cumulative_pct[i],
            "loadings": [round(float(val), 4) for val in pca_full.components_[i]],
        }
        for i in range(3)
    ]

    return {
        "pca_2d": pca_2d,
        "pcs_full": pcs_full,
        "explained_pct": explained_pct,
        "cumulative_pct": cumulative_pct,
        "components_summary": components_summary,
        "retained_variance_2d": cumulative_pct[1],
    }


# ---------------------------------------------------------------------------
# 6. K-Means Clustering & Segment Summary
# ---------------------------------------------------------------------------

def apply_kmeans(df: pd.DataFrame, pca_2d: np.ndarray, n_clusters: int = 3) -> Dict[str, Any]:
    """
    Apply K-Means clustering (k=3) on the 2D PCA representation [PC1, PC2].
    Clusters are sorted deterministically by average Annual Spend (ascending)
    so Cluster 0 = Low-Value, Cluster 1 = Medium-Value, Cluster 2 = High-Value.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    raw_labels = kmeans.fit_predict(pca_2d)

    # Order clusters by mean Annual Spend ascending so labels are always meaningful
    cluster_means = []
    for cid in range(n_clusters):
        mask = raw_labels == cid
        mean_spend = float(df.loc[mask, "Annual Spend (₹)"].mean())
        cluster_means.append((cid, mean_spend))
    cluster_means.sort(key=lambda item: item[1])

    remap = {old_id: new_id for new_id, (old_id, _) in enumerate(cluster_means)}
    ordered_labels = np.array([remap[lbl] for lbl in raw_labels])

    # Reorder centroids to match Low, Medium, High
    ordered_centroids = np.zeros_like(kmeans.cluster_centers_)
    for old_id, new_id in remap.items():
        ordered_centroids[new_id] = kmeans.cluster_centers_[old_id]

    return {
        "labels": ordered_labels,
        "centroids": ordered_centroids,
        "inertia": round(float(kmeans.inertia_), 3),
    }


def summarize_customer_segments(
    df: pd.DataFrame,
    labels: np.ndarray,
    pca_2d: np.ndarray,
    centroids: np.ndarray,
) -> Dict[str, Any]:
    """
    Generate detailed business summaries for each discovered customer segment
    along with 2D scatter coordinates for visualization.
    """
    tier_metadata = [
        {
            "tier": "Low-Value Customers",
            "badge": "LOW-VALUE CUSTOMERS",
            "recommendation": "Discount Coupons",
            "description": "Price-sensitive shoppers with fewer monthly visits. Respond well to seasonal discounts and introductory offers.",
            "color": "#3b82f6",
            "theme": "low",
        },
        {
            "tier": "Medium-Value Customers",
            "badge": "MEDIUM-VALUE CUSTOMERS",
            "recommendation": "Loyalty Points",
            "description": "Consistent repeat buyers with healthy visit frequency. Ideal for points-based rewards and bundle upsells.",
            "color": "#7c3aed",
            "theme": "medium",
        },
        {
            "tier": "High-Value Customers",
            "badge": "HIGH-VALUE CUSTOMERS",
            "recommendation": "VIP Offers",
            "description": "Top revenue contributors with frequent visits and large baskets. Retain with exclusive previews and VIP perks.",
            "color": "#0d9488",
            "theme": "high",
        },
    ]

    segments = []
    for idx in range(3):
        mask = labels == idx
        sub_df = df[mask]
        meta = tier_metadata[idx]

        avg_spend = float(sub_df["Annual Spend (₹)"].mean())
        avg_visits = float(sub_df["Visits Per Month"].mean())
        avg_basket = float(sub_df["Average Basket Value (₹)"].mean())

        segments.append({
            "cluster_id": idx,
            "tier": meta["tier"],
            "badge": meta["badge"],
            "count": int(mask.sum()),
            "avg_spend": round(avg_spend, 2),
            "avg_spend_k": f"₹{avg_spend / 1000:.1f}k",
            "avg_visits": round(avg_visits, 1),
            "avg_basket": round(avg_basket, 0),
            "avg_basket_display": f"₹{avg_basket:,.0f}",
            "recommendation": meta["recommendation"],
            "description": meta["description"],
            "color": meta["color"],
            "theme": meta["theme"],
            "centroid_pc1": round(float(centroids[idx, 0]), 3),
            "centroid_pc2": round(float(centroids[idx, 1]), 3),
        })

    scatter_points = []
    for i, (_, row) in enumerate(df.iterrows()):
        cluster_idx = int(labels[i])
        scatter_points.append({
            "customer_id": str(row[ID_COLUMN]),
            "pc1": round(float(pca_2d[i, 0]), 4),
            "pc2": round(float(pca_2d[i, 1]), 4),
            "cluster": cluster_idx,
            "tier": tier_metadata[cluster_idx]["tier"],
            "annual_spend": int(row["Annual Spend (₹)"]),
            "visits_per_month": float(row["Visits Per Month"]),
            "avg_basket_value": int(row["Average Basket Value (₹)"]),
        })

    return {
        "segments": segments,
        "scatter_points": scatter_points,
    }


# ---------------------------------------------------------------------------
# 7. Matplotlib Fallback Chart Generation (for offline reliability)
# ---------------------------------------------------------------------------

def generate_matplotlib_fallbacks(
    pca_res: Dict[str, Any],
    seg_res: Dict[str, Any],
    centroids: np.ndarray,
) -> Dict[str, str]:
    """
    Generate crisp base64-encoded Matplotlib PNGs as an automatic offline fallback
    in case Chart.js CDN is unavailable during a classroom presentation.
    """
    # 1. Explained Variance Bar Chart
    fig1, ax1 = plt.subplots(figsize=(6.2, 3.6), dpi=130)
    components = ["PC1", "PC2", "PC3"]
    variances = pca_res["explained_pct"]
    cumulatives = pca_res["cumulative_pct"]
    colors = ["#3b82f6", "#7c3aed", "#94a3b8"]

    bars = ax1.bar(components, variances, color=colors, width=0.52, label="Individual Variance (%)")
    ax1.plot(components, cumulatives, color="#0f172a", marker="o", linewidth=2, label="Cumulative Variance (%)")
    for bar, val in zip(bars, variances):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Variance Explained (%)")
    ax1.set_title("PCA Explained Variance", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=8)
    fig1.tight_layout()

    buf1 = io.BytesIO()
    fig1.savefig(buf1, format="png")
    plt.close(fig1)
    variance_img = base64.b64encode(buf1.getvalue()).decode("utf-8")

    # 2. K-Means PC1 vs PC2 Scatter Plot
    fig2, ax2 = plt.subplots(figsize=(6.4, 4.0), dpi=130)
    points = seg_res["scatter_points"]
    tier_styles = [
        (0, "Low-Value", "#3b82f6"),
        (1, "Medium-Value", "#7c3aed"),
        (2, "High-Value", "#0d9488"),
    ]
    for cid, label, color in tier_styles:
        xs = [p["pc1"] for p in points if p["cluster"] == cid]
        ys = [p["pc2"] for p in points if p["cluster"] == cid]
        ax2.scatter(xs, ys, c=color, label=label, alpha=0.85, s=46, edgecolors="white", linewidth=0.6)

    ax2.scatter(
        centroids[:, 0], centroids[:, 1],
        c="#0f172a", marker="X", s=130, label="Cluster Centroids", zorder=5
    )
    ax2.axhline(0, color="#cbd5e1", linewidth=0.9, linestyle="--")
    ax2.axvline(0, color="#cbd5e1", linewidth=0.9, linestyle="--")
    ax2.set_xlabel("Principal Component 1 (PC1)")
    ax2.set_ylabel("Principal Component 2 (PC2)")
    ax2.set_title("Customer Segments in 2D PCA Space", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(frameon=False, fontsize=8)
    fig2.tight_layout()

    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png")
    plt.close(fig2)
    scatter_img = base64.b64encode(buf2.getvalue()).decode("utf-8")

    return {
        "variance_chart_b64": f"data:image/png;base64,{variance_img}",
        "scatter_chart_b64": f"data:image/png;base64,{scatter_img}",
    }


# ---------------------------------------------------------------------------
# 8. Flask Routes & JSON API Endpoints
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Render the main interactive educational web page."""
    df = get_active_dataset()
    return render_template(
        "index.html",
        total_customers=len(df),
        total_features=len(FEATURE_COLUMNS),
        reference_results=PPT_REFERENCE_RESULTS,
    )


@app.route("/api/dataset", methods=["GET"])
def api_get_dataset():
    """Return the currently loaded customer dataset and metadata."""
    df = get_active_dataset()
    return jsonify({
        "status": "success",
        "is_synthetic": IS_SYNTHETIC_DATASET,
        "total_customers": int(len(df)),
        "total_features": len(FEATURE_COLUMNS),
        "features": FEATURE_COLUMNS,
        "records": dataframe_to_records(df),
    })


@app.route("/api/dataset/generate", methods=["POST"])
def api_generate_dataset():
    """Generate a fresh synthetic dataset (or reset to the default seed=42 dataset)."""
    global CURRENT_DATASET, IS_SYNTHETIC_DATASET
    payload = request.get_json(silent=True) or {}
    use_default = bool(payload.get("default", False))

    seed = 42 if use_default else int(np.random.SeedSequence().entropy % 100000)
    CURRENT_DATASET = generate_synthetic_dataset(n_customers=60, seed=seed)
    IS_SYNTHETIC_DATASET = True

    if use_default:
        os.makedirs(DATASET_DIR, exist_ok=True)
        CURRENT_DATASET.to_csv(DEFAULT_CSV_PATH, index=False, encoding="utf-8-sig")

    return jsonify({
        "status": "success",
        "message": (
            "Default 60-customer synthetic dataset restored."
            if use_default
            else "Fresh 60-customer synthetic dataset generated."
        ),
        "is_synthetic": True,
        "total_customers": int(len(CURRENT_DATASET)),
        "records": dataframe_to_records(CURRENT_DATASET),
    })


@app.route("/api/dataset/upload", methods=["POST"])
def api_upload_dataset():
    """Validate and load a user-uploaded CSV customer dataset."""
    global CURRENT_DATASET, IS_SYNTHETIC_DATASET

    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No CSV file provided."}), 400

    uploaded = request.files["file"]
    if not uploaded or uploaded.filename == "":
        return jsonify({"status": "error", "message": "Please select a CSV file to upload."}), 400

    if not uploaded.filename.lower().endswith(".csv"):
        return jsonify({"status": "error", "message": "Only .csv files are supported."}), 400

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        return jsonify({"status": "error", "message": f"Could not parse CSV file: {exc}"}), 400

    parsed_df, error_msg = _match_csv_columns(raw_df)
    if error_msg is not None or parsed_df is None:
        return jsonify({"status": "error", "message": error_msg}), 400

    CURRENT_DATASET = parsed_df
    IS_SYNTHETIC_DATASET = False

    return jsonify({
        "status": "success",
        "message": f"Uploaded '{uploaded.filename}' ({len(parsed_df)} customers) successfully.",
        "is_synthetic": False,
        "total_customers": int(len(parsed_df)),
        "records": dataframe_to_records(parsed_df),
    })


@app.route("/api/dataset/download", methods=["GET"])
def api_download_dataset():
    """Download the currently active dataset (or default sample) as a CSV file."""
    df = get_active_dataset()
    csv_bytes = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    buffer = io.BytesIO(csv_bytes)
    buffer.seek(0)
    return send_file(
        buffer,
        mimetype="text/csv",
        as_attachment=True,
        download_name="customers_sample.csv",
    )


@app.route("/api/standardize", methods=["POST"])
def api_standardize():
    """Run Step 1: Data Standardization Z = (X - Mean) / Standard Deviation."""
    df = get_active_dataset()
    std_res = standardize_data(df)
    return jsonify({
        "status": "success",
        "n_samples": std_res["n_samples"],
        "feature_stats": std_res["feature_stats"],
        "original_records": std_res["original_records"],
        "standardized_records": std_res["standardized_records"],
    })


@app.route("/api/covariance", methods=["POST"])
def api_covariance():
    """Run Step 2: Covariance Matrix C = (1/n) Z^T Z."""
    df = get_active_dataset()
    std_res = standardize_data(df)
    cov_res = calculate_covariance_matrix(std_res["Z"])
    return jsonify({
        "status": "success",
        "matrix": cov_res["matrix"],
        "labels": cov_res["labels"],
        "is_symmetric": cov_res["is_symmetric"],
        "trace": cov_res["trace"],
        "pair_insights": cov_res["pair_insights"],
    })


@app.route("/api/eigen", methods=["POST"])
def api_eigen():
    """Run Step 3: Eigenvalues & Eigenvectors via numpy.linalg.eigh()."""
    df = get_active_dataset()
    std_res = standardize_data(df)
    cov_res = calculate_covariance_matrix(std_res["Z"])
    eigen_res = calculate_eigen(cov_res["cov_matrix"])
    pca_res = apply_pca(std_res["Z"])

    # Include 2D points so the eigenvector direction plot can draw data + PC axes
    direction_points = [
        {"pc1": round(float(pca_res["pca_2d"][i, 0]), 3), "pc2": round(float(pca_res["pca_2d"][i, 1]), 3)}
        for i in range(len(df))
    ]

    return jsonify({
        "status": "success",
        "eigenvalues": eigen_res["eigenvalues"],
        "eigenvectors": eigen_res["eigenvectors"],
        "eigen_details": eigen_res["eigen_details"],
        "direction_points": direction_points,
    })


@app.route("/api/pca", methods=["POST"])
def api_pca():
    """Run Step 4: Principal Component Analysis (3D -> 2D)."""
    df = get_active_dataset()
    std_res = standardize_data(df)
    pca_res = apply_pca(std_res["Z"])

    projected_records = [
        {
            "customer_id": str(df.iloc[i][ID_COLUMN]),
            "pc1": round(float(pca_res["pcs_full"][i, 0]), 4),
            "pc2": round(float(pca_res["pcs_full"][i, 1]), 4),
            "pc3": round(float(pca_res["pcs_full"][i, 2]), 4),
        }
        for i in range(len(df))
    ]

    return jsonify({
        "status": "success",
        "explained_pct": pca_res["explained_pct"],
        "cumulative_pct": pca_res["cumulative_pct"],
        "components_summary": pca_res["components_summary"],
        "retained_variance_2d": pca_res["retained_variance_2d"],
        "projected_records": projected_records,
        "reference": PPT_REFERENCE_RESULTS,
    })


@app.route("/api/clustering", methods=["POST"])
def api_clustering():
    """Run Step 5: K-Means Clustering (k=3) on PCA-reduced customer data."""
    df = get_active_dataset()
    std_res = standardize_data(df)
    pca_res = apply_pca(std_res["Z"])
    km_res = apply_kmeans(df, pca_res["pca_2d"], n_clusters=3)
    seg_res = summarize_customer_segments(df, km_res["labels"], pca_res["pca_2d"], km_res["centroids"])
    fallbacks = generate_matplotlib_fallbacks(pca_res, seg_res, km_res["centroids"])

    return jsonify({
        "status": "success",
        "inertia": km_res["inertia"],
        "segments": seg_res["segments"],
        "scatter_points": seg_res["scatter_points"],
        "centroids": [
            {"pc1": round(float(c[0]), 4), "pc2": round(float(c[1]), 4)}
            for c in km_res["centroids"]
        ],
        "fallback_charts": fallbacks,
        "reference": PPT_REFERENCE_RESULTS,
    })


@app.route("/api/analyze/complete", methods=["POST"])
def api_complete_analysis():
    """
    Execute the entire end-to-end mathematical & ML pipeline in one call:
    Dataset -> Standardization -> Covariance -> Eigen -> PCA -> K-Means -> Summary.
    """
    try:
        df = get_active_dataset()
        std_res = standardize_data(df)
        cov_res = calculate_covariance_matrix(std_res["Z"])
        eigen_res = calculate_eigen(cov_res["cov_matrix"])
        pca_res = apply_pca(std_res["Z"])
        km_res = apply_kmeans(df, pca_res["pca_2d"], n_clusters=3)
        seg_res = summarize_customer_segments(df, km_res["labels"], pca_res["pca_2d"], km_res["centroids"])
        fallbacks = generate_matplotlib_fallbacks(pca_res, seg_res, km_res["centroids"])

        projected_records = [
            {
                "customer_id": str(df.iloc[i][ID_COLUMN]),
                "pc1": round(float(pca_res["pcs_full"][i, 0]), 4),
                "pc2": round(float(pca_res["pcs_full"][i, 1]), 4),
                "pc3": round(float(pca_res["pcs_full"][i, 2]), 4),
            }
            for i in range(len(df))
        ]

        return jsonify({
            "status": "success",
            "message": f"Complete analysis finished for {len(df)} customers across 3 segments.",
            "summary": {
                "total_customers": int(len(df)),
                "total_features": len(FEATURE_COLUMNS),
                "principal_components": 3,
                "customer_segments": 3,
                "is_synthetic": IS_SYNTHETIC_DATASET,
            },
            "dataset": dataframe_to_records(df),
            "standardization": {
                "n_samples": std_res["n_samples"],
                "feature_stats": std_res["feature_stats"],
                "original_records": std_res["original_records"],
                "standardized_records": std_res["standardized_records"],
            },
            "covariance": {
                "matrix": cov_res["matrix"],
                "labels": cov_res["labels"],
                "is_symmetric": cov_res["is_symmetric"],
                "trace": cov_res["trace"],
                "pair_insights": cov_res["pair_insights"],
            },
            "eigen": {
                "eigenvalues": eigen_res["eigenvalues"],
                "eigenvectors": eigen_res["eigenvectors"],
                "eigen_details": eigen_res["eigen_details"],
            },
            "pca": {
                "explained_pct": pca_res["explained_pct"],
                "cumulative_pct": pca_res["cumulative_pct"],
                "components_summary": pca_res["components_summary"],
                "retained_variance_2d": pca_res["retained_variance_2d"],
                "projected_records": projected_records,
            },
            "clustering": {
                "inertia": km_res["inertia"],
                "segments": seg_res["segments"],
                "scatter_points": seg_res["scatter_points"],
                "centroids": [
                    {"pc1": round(float(c[0]), 4), "pc2": round(float(c[1]), 4)}
                    for c in km_res["centroids"]
                ],
            },
            "fallback_charts": fallbacks,
            "reference": PPT_REFERENCE_RESULTS,
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": f"Analysis failed: {exc}"}), 500


if __name__ == "__main__":
    # Ensure default synthetic dataset exists on startup
    get_active_dataset()
    app.run(debug=True, host="127.0.0.1", port=5000)
