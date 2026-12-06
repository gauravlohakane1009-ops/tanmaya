import io
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as seg_app


@pytest.fixture
def client():
    seg_app.CURRENT_DATASET = None
    seg_app.app.config["TESTING"] = True
    with seg_app.app.test_client() as c:
        yield c


def test_default_dataset_and_math_pipeline():
    df = seg_app.generate_synthetic_dataset(n_customers=60, seed=42)
    assert len(df) == 60
    assert list(df.columns) == [
        "Customer ID",
        "Annual Spend (₹)",
        "Visits Per Month",
        "Average Basket Value (₹)",
    ]

    std = seg_app.standardize_data(df)
    Z = std["Z"]
    assert Z.shape == (60, 3)
    assert np.allclose(np.mean(Z, axis=0), 0.0, atol=1e-10)
    assert np.allclose(np.std(Z, axis=0, ddof=0), 1.0, atol=1e-10)

    cov = seg_app.calculate_covariance_matrix(Z)
    C = cov["cov_matrix"]
    assert C.shape == (3, 3)
    assert cov["is_symmetric"] is True
    assert np.isclose(cov["trace"], 3.0, atol=1e-3)

    eig = seg_app.calculate_eigen(C)
    vals = eig["eigenvalues"]
    assert vals[0] >= vals[1] >= vals[2] > 0
    assert np.isclose(sum(vals), 3.0, atol=1e-2)

    pca = seg_app.apply_pca(Z)
    assert len(pca["explained_pct"]) == 3
    assert np.isclose(sum(pca["explained_pct"]), 100.0, atol=0.1)

    km = seg_app.apply_kmeans(df, pca["pca_2d"], n_clusters=3)
    seg = seg_app.summarize_customer_segments(df, km["labels"], pca["pca_2d"], km["centroids"])
    assert len(seg["segments"]) == 3
    assert sum(s["count"] for s in seg["segments"]) == 60
    # Ensure segments are sorted Low < Medium < High by average spend
    spends = [s["avg_spend"] for s in seg["segments"]]
    assert spends[0] < spends[1] < spends[2]


def test_flask_endpoints_and_csv_validation(client):
    # Home page
    r = client.get("/")
    assert r.status_code == 200
    assert b"Customer Segmentation Using Eigenvalues and Eigenvectors" in r.data

    # Dataset GET & Download
    r = client.get("/api/dataset")
    assert r.status_code == 200
    assert r.get_json()["total_customers"] == 60

    r = client.get("/api/dataset/download")
    assert r.status_code == 200
    assert b"Annual Spend" in r.data

    # Step-by-step endpoints
    assert client.post("/api/standardize").status_code == 200
    assert client.post("/api/covariance").status_code == 200
    assert client.post("/api/eigen").status_code == 200
    assert client.post("/api/pca").status_code == 200
    assert client.post("/api/clustering").status_code == 200

    # Complete analysis endpoint
    comp = client.post("/api/analyze/complete")
    assert comp.status_code == 200
    payload = comp.get_json()
    assert payload["status"] == "success"
    assert len(payload["clustering"]["segments"]) == 3
    assert payload["fallback_charts"]["variance_chart_b64"].startswith("data:image/png;base64,")
    assert payload["fallback_charts"]["scatter_chart_b64"].startswith("data:image/png;base64,")

    # Generate new sample & restore default
    gen = client.post("/api/dataset/generate", json={"default": False})
    assert gen.status_code == 200
    assert gen.get_json()["total_customers"] == 60

    # Invalid CSV upload should return 400
    bad_csv = (io.BytesIO(b"foo,bar\n1,2\n"), "bad.csv")
    up_bad = client.post("/api/dataset/upload", data={"file": bad_csv}, content_type="multipart/form-data")
    assert up_bad.status_code == 400

    # Valid CSV upload should succeed
    good_csv = (
        io.BytesIO(
            b"Customer ID,Annual Spend,Visits Per Month,Average Basket Value\n"
            b"C1,15000,2,500\nC2,20000,3,600\nC3,40000,8,1100\n"
            b"C4,45000,9,1200\nC5,70000,14,1800\nC6,75000,15,1900\n"
        ),
        "valid.csv",
    )
    up_good = client.post("/api/dataset/upload", data={"file": good_csv}, content_type="multipart/form-data")
    assert up_good.status_code == 200
    assert up_good.get_json()["total_customers"] == 6
    assert up_good.get_json()["is_synthetic"] is False
