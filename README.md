# Customer Segmentation Using Eigenvalues and Eigenvectors

An interactive, beginner-friendly educational web application built with **Python Flask, NumPy, Pandas, Scikit-learn, Chart.js, and Matplotlib** for an Engineering Mathematics college presentation and practical demonstration.

## Features
- **Interactive Dashboard**: Summary cards, 8-step pipeline tracker, and one-click **Run Complete Analysis** button.
- **Customer Dataset Manager**: 60 synthetic customers with **Annual Spend (₹)**, **Visits Per Month**, and **Average Basket Value (₹)**; search, filter, download CSV, generate fresh sample data, or upload a custom CSV.
- **Data Standardization**: Computes $Z = (X - \mu) / \sigma$ and compares original vs standardized tables.
- **Covariance Matrix**: Computes $C = \frac{1}{n} Z^T Z$ using NumPy, checks symmetry, and interprets feature relationships.
- **Eigenvalues & Eigenvectors**: Uses `numpy.linalg.eigh()`, sorts $\lambda_1 \ge \lambda_2 \ge \lambda_3$, explains each component, and visualizes eigenvector directions.
- **PCA (Principal Component Analysis)**: Reduces 3D features into 2D (`PC1`, `PC2`) with an Explained Variance Bar Chart and separates **Live Calculated Results** from **Presentation Reference Results**.
- **K-Means Clustering ($k=3$)**: Discovers Low-Value, Medium-Value, and High-Value segments, plots customers in 2D PCA space, and recommends business actions.
- **Learning, Applications & Conclusion**: Beginner-friendly mathematical explanations, 4 real-world industry cards, and a presentation closing section.

## Project Structure
```text
Tanmaya/
├── app.py                  # Flask backend & modular mathematical functions
├── requirements.txt        # Python dependencies
├── README.md               # Setup & usage instructions
├── dataset/
│   └── customers.csv       # Default 60-customer synthetic dataset
├── templates/
│   └── index.html          # Light-theme responsive HTML5 template
└── static/
    ├── css/
    │   └── style.css       # Light-theme CSS3 styling
    └── js/
        └── script.js       # Interactive UI & Chart.js / Matplotlib fallback logic
```

## Installation & Running Locally

1. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Flask application:**
   ```bash
   python app.py
   ```

4. **Open in your browser:**
   Visit [http://127.0.0.1:5000](http://127.0.0.1:5000) and click **Run Complete Analysis**.
