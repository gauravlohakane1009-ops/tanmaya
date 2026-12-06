/**
 * Customer Segmentation Using Eigenvalues and Eigenvectors
 * Frontend Interactive Controller (Vanilla JavaScript + Chart.js / Matplotlib Fallback)
 */

(() => {
  "use strict";

  // Application state
  let currentRecords = [];
  let eigenChart = null;
  let pcaVarianceChart = null;
  let kmeansScatterChart = null;

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = String(text ?? "");
    return div.innerHTML;
  }

  function formatRupees(value) {
    return "₹" + Number(value).toLocaleString("en-IN");
  }

  function showBanner(type, message) {
    const banner = $("analysis-banner");
    const spinner = $("analysis-spinner");
    const textEl = $("analysis-banner-text");

    banner.className = `status-banner ${type}`;
    textEl.textContent = message;
    if (type === "loading") {
      spinner.classList.remove("hidden");
    } else {
      spinner.classList.add("hidden");
    }
  }

  function setPipelineStep(upToStep, state = "done") {
    const steps = document.querySelectorAll("#pipeline-tracker .pipeline-step");
    steps.forEach((el) => {
      const stepNum = Number(el.dataset.step);
      el.classList.remove("active", "done");
      if (state === "reset") return;
      if (stepNum < upToStep) {
        el.classList.add("done");
      } else if (stepNum === upToStep) {
        el.classList.add(state);
      }
    });
  }

  function updateSummaryCards(totalCustomers, isSynthetic) {
    $("stat-customers").textContent = totalCustomers;
    $("stat-features").textContent = "3";
    $("stat-pcs").textContent = "3";
    $("stat-segments").textContent = "3";

    const notice = $("dataset-origin-notice");
    if (isSynthetic) {
      notice.innerHTML =
        "<strong>Synthetic Dataset Notice:</strong> The active dataset of <strong>" +
        escapeHtml(totalCustomers) +
        " customers</strong> is <strong>synthetically generated</strong> for this educational demonstration. You may also upload your own CSV file.";
    } else {
      notice.innerHTML =
        "<strong>Custom CSV Loaded:</strong> Currently analyzing your uploaded dataset of <strong>" +
        escapeHtml(totalCustomers) +
        " customers</strong>. All mathematical calculations below run directly on your data.";
    }
  }

  // --------------------------------------------------------------------------
  // 1. Dataset Table, Search & Filter
  // --------------------------------------------------------------------------
  async function loadDataset() {
    try {
      const res = await fetch("/api/dataset");
      const data = await res.json();
      if (data.status !== "success") throw new Error(data.message || "Failed to load dataset.");
      currentRecords = data.records;
      updateSummaryCards(data.total_customers, data.is_synthetic);
      renderDatasetTable();
      setPipelineStep(1, "done");
    } catch (err) {
      showBanner("error", err.message);
    }
  }

  function renderDatasetTable() {
    const tbody = $("dataset-tbody");
    const query = ($("search-customers").value || "").trim().toLowerCase();
    const filter = $("filter-customers").value;

    const filtered = currentRecords.filter((row) => {
      const matchesQuery =
        !query ||
        row.customer_id.toLowerCase().includes(query) ||
        String(row.annual_spend).includes(query) ||
        String(row.visits_per_month).includes(query) ||
        String(row.avg_basket_value).includes(query);

      let matchesFilter = true;
      if (filter === "low") matchesFilter = row.annual_spend < 30000;
      else if (filter === "medium") matchesFilter = row.annual_spend >= 30000 && row.annual_spend <= 55000;
      else if (filter === "high") matchesFilter = row.annual_spend > 55000;

      return matchesQuery && matchesFilter;
    });

    $("dataset-count-label").textContent = `Showing ${filtered.length} of ${currentRecords.length} customers`;

    if (filtered.length === 0) {
      tbody.innerHTML = '<tr><td colspan="4" class="muted-center">No customer records match your search/filter.</td></tr>';
      return;
    }

    tbody.innerHTML = filtered
      .map(
        (r) => `
      <tr>
        <td><strong>${escapeHtml(r.customer_id)}</strong></td>
        <td>${formatRupees(r.annual_spend)}</td>
        <td>${Number(r.visits_per_month).toFixed(1)}</td>
        <td>${formatRupees(r.avg_basket_value)}</td>
      </tr>`
      )
      .join("");
  }

  async function generateSampleData(useDefault = false) {
    showBanner("loading", useDefault ? "Restoring default 60-customer dataset..." : "Generating fresh synthetic dataset...");
    try {
      const res = await fetch("/api/dataset/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ default: useDefault }),
      });
      const data = await res.json();
      if (data.status !== "success") throw new Error(data.message);
      currentRecords = data.records;
      updateSummaryCards(data.total_customers, data.is_synthetic);
      renderDatasetTable();
      setPipelineStep(1, "done");
      showBanner("success", data.message + " Click 'Run Complete Analysis' to update all sections.");
    } catch (err) {
      showBanner("error", err.message);
    }
  }

  async function handleCsvUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    showBanner("loading", `Validating and loading ${file.name}...`);
    try {
      const res = await fetch("/api/dataset/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok || data.status !== "success") {
        throw new Error(data.message || "CSV upload failed.");
      }
      currentRecords = data.records;
      updateSummaryCards(data.total_customers, false);
      renderDatasetTable();
      setPipelineStep(1, "done");
      showBanner("success", data.message + " Click 'Run Complete Analysis' to compute results on your data.");
    } catch (err) {
      showBanner("error", err.message);
    } finally {
      event.target.value = "";
    }
  }

  // --------------------------------------------------------------------------
  // 2. Render Standardization
  // --------------------------------------------------------------------------
  function renderStandardization(std) {
    const statsHtml = `
      <div class="feature-stat-grid">
        ${std.feature_stats
          .map(
            (s) => `
          <div class="feature-stat-item">
            <div class="feature-stat-name">${escapeHtml(s.feature)}</div>
            <div class="feature-stat-row"><span>Mean (&mu;):</span><strong>${Number(s.mean).toLocaleString("en-IN")}</strong></div>
            <div class="feature-stat-row"><span>Std Dev (&sigma;):</span><strong>${Number(s.std).toLocaleString("en-IN")}</strong></div>
          </div>`
          )
          .join("")}
      </div>`;
    $("std-stats-container").innerHTML = statsHtml;

    $("std-original-tbody").innerHTML = std.original_records
      .map(
        (r) => `
      <tr>
        <td><strong>${escapeHtml(r.customer_id)}</strong></td>
        <td>${formatRupees(r.annual_spend)}</td>
        <td>${Number(r.visits_per_month).toFixed(1)}</td>
        <td>${formatRupees(r.avg_basket_value)}</td>
      </tr>`
      )
      .join("");

    $("std-z-tbody").innerHTML = std.standardized_records
      .map(
        (r) => `
      <tr>
        <td><strong>${escapeHtml(r.customer_id)}</strong></td>
        <td>${r.z_spend >= 0 ? "+" : ""}${r.z_spend.toFixed(4)}</td>
        <td>${r.z_visits >= 0 ? "+" : ""}${r.z_visits.toFixed(4)}</td>
        <td>${r.z_basket >= 0 ? "+" : ""}${r.z_basket.toFixed(4)}</td>
      </tr>`
      )
      .join("");
  }

  async function runStandardize() {
    showBanner("loading", "Performing Z-score standardization...");
    try {
      const res = await fetch("/api/standardize", { method: "POST" });
      const data = await res.json();
      if (data.status !== "success") throw new Error(data.message);
      renderStandardization(data);
      setPipelineStep(2, "done");
      showBanner("success", "Data standardization complete: Z = (X - Mean) / Standard Deviation.");
    } catch (err) {
      showBanner("error", err.message);
    }
  }

  // --------------------------------------------------------------------------
  // 3. Render Covariance Matrix
  // --------------------------------------------------------------------------
  function renderCovariance(cov) {
    const symBadge = $("cov-symmetry-badge");
    if (cov.is_symmetric) {
      symBadge.classList.remove("hidden");
    }

    const labels = cov.labels;
    const matrixRowsHtml = cov.matrix
      .map((row, i) => {
        const cells = row
          .map((val) => {
            const intensity = Math.min(Math.abs(val), 1) * 0.22;
            const bg = `rgba(59, 130, 246, ${intensity.toFixed(2)})`;
            return `<td style="background:${bg}">${val.toFixed(4)}</td>`;
          })
          .join("");
        return `<tr><th>${escapeHtml(labels[i])}</th>${cells}</tr>`;
      })
      .join("");

    $("covariance-matrix-container").innerHTML = `
      <div class="matrix-bracket-wrap">
        <table class="matrix-table">
          <thead>
            <tr>
              <th></th>
              ${labels.map((l) => `<th>${escapeHtml(l)}</th>`).join("")}
            </tr>
          </thead>
          <tbody>${matrixRowsHtml}</tbody>
        </table>
      </div>`;

    $("covariance-trace").textContent = `Matrix Trace (Sum of diagonal variances) = ${cov.trace.toFixed(4)}`;

    $("covariance-pairs").innerHTML = cov.pair_insights
      .map(
        (p) => `
      <div class="pair-pill">
        <span><strong>${escapeHtml(p.pair)}:</strong> ${p.value.toFixed(4)}</span>
        <span class="hint-text">${escapeHtml(p.interpretation)}</span>
      </div>`
      )
      .join("");
  }

  async function runCovariance() {
    showBanner("loading", "Calculating 3x3 covariance matrix C = (1/n) Z^T Z...");
    try {
      const res = await fetch("/api/covariance", { method: "POST" });
      const data = await res.json();
      if (data.status !== "success") throw new Error(data.message);
      renderCovariance(data);
      setPipelineStep(3, "done");
      showBanner("success", "Covariance matrix calculated and symmetry verified.");
    } catch (err) {
      showBanner("error", err.message);
    }
  }

  // --------------------------------------------------------------------------
  // 4. Render Eigenvalues, Eigenvectors & Direction Visual
  // --------------------------------------------------------------------------
  function renderEigen(eigen, directionPoints) {
    $("eigen-results-container").innerHTML = `
      <div class="eigen-card-list">
        ${eigen.eigen_details
          .map(
            (item) => `
          <div class="eigen-item">
            <div class="eigen-item-head">
              <span class="eigen-val-badge">${escapeHtml(item.symbol)} (${escapeHtml(item.pc_label)}) = ${item.eigenvalue.toFixed(4)}</span>
              <span class="chip chip-blue">${item.variance_pct.toFixed(2)}% variance (Cum: ${item.cumulative_pct.toFixed(2)}%)</span>
            </div>
            <div class="eigen-vec-line">
              v<sub>${item.index}</sub> = [${item.eigenvector.map((v) => (v >= 0 ? "+" : "") + v.toFixed(4)).join(", ")}]<sup>T</sup>
            </div>
            <p class="eigen-desc">${escapeHtml(item.interpretation)}</p>
          </div>`
          )
          .join("")}
      </div>`;

    if (directionPoints && directionPoints.length > 0) {
      renderEigenDirectionChart(directionPoints, eigen.eigen_details);
    }
  }

  function renderEigenDirectionChart(points, eigenDetails) {
    const emptyEl = $("eigen-canvas-empty");
    const canvas = $("eigen-direction-chart");
    emptyEl.classList.add("hidden");

    if (typeof Chart === "undefined") {
      drawOfflineEigenCanvas(canvas, points);
      return;
    }

    if (eigenChart) eigenChart.destroy();

    const maxExtent = Math.max(2.5, ...points.map((p) => Math.abs(p.pc1)), ...points.map((p) => Math.abs(p.pc2))) * 1.15;
    const lam1 = eigenDetails[0] ? eigenDetails[0].eigenvalue.toFixed(2) : "λ1";
    const lam2 = eigenDetails[1] ? eigenDetails[1].eigenvalue.toFixed(2) : "λ2";

    // Custom plugin drawing orthogonal eigenvector arrows v1 (PC1) and v2 (PC2)
    const arrowPlugin = {
      id: "eigenArrows",
      afterDatasetsDraw(chart) {
        const { ctx, scales } = chart;
        const x0 = scales.x.getPixelForValue(0);
        const y0 = scales.y.getPixelForValue(0);

        const drawArrow = (tx, ty, color, label) => {
          const x1 = scales.x.getPixelForValue(tx);
          const y1 = scales.y.getPixelForValue(ty);
          const angle = Math.atan2(y1 - y0, x1 - x0);

          ctx.save();
          ctx.strokeStyle = color;
          ctx.fillStyle = color;
          ctx.lineWidth = 2.6;

          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();

          // Arrowhead
          const headLen = 10;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x1 - headLen * Math.cos(angle - Math.PI / 6), y1 - headLen * Math.sin(angle - Math.PI / 6));
          ctx.lineTo(x1 - headLen * Math.cos(angle + Math.PI / 6), y1 - headLen * Math.sin(angle + Math.PI / 6));
          ctx.closePath();
          ctx.fill();

          ctx.font = "bold 12px Inter, Segoe UI, sans-serif";
          ctx.fillText(label, x1 + 6, y1 - 6);
          ctx.restore();
        };

        drawArrow(maxExtent * 0.72, 0, "#2563eb", `v1 (PC1, λ=${lam1})`);
        drawArrow(0, maxExtent * 0.55, "#7c3aed", `v2 (PC2, λ=${lam2})`);
      },
    };

    eigenChart = new Chart(canvas, {
      type: "scatter",
      data: {
        datasets: [
          {
            label: "Customers (Standardized PC1 vs PC2)",
            data: points.map((p) => ({ x: p.pc1, y: p.pc2 })),
            backgroundColor: "rgba(59, 130, 246, 0.55)",
            borderColor: "#2563eb",
            pointRadius: 4.5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: true, position: "bottom" },
        },
        scales: {
          x: {
            min: -maxExtent,
            max: maxExtent,
            title: { display: true, text: "Principal Direction v1 (PC1)" },
            grid: { color: "#e2e8f0" },
          },
          y: {
            min: -maxExtent * 0.75,
            max: maxExtent * 0.75,
            title: { display: true, text: "Orthogonal Direction v2 (PC2)" },
            grid: { color: "#e2e8f0" },
          },
        },
      },
      plugins: [arrowPlugin],
    });
  }

  function drawOfflineEigenCanvas(canvas, points) {
    const ctx = canvas.getContext("2d");
    const w = (canvas.width = canvas.parentElement.clientWidth || 480);
    const h = (canvas.height = 280);
    ctx.clearRect(0, 0, w, h);
    const cx = w / 2;
    const cy = h / 2;
    const scale = 42;

    // Axes
    ctx.strokeStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.moveTo(20, cy);
    ctx.lineTo(w - 20, cy);
    ctx.moveTo(cx, 20);
    ctx.lineTo(cx, h - 20);
    ctx.stroke();

    // Points
    ctx.fillStyle = "rgba(59,130,246,0.65)";
    points.forEach((p) => {
      ctx.beginPath();
      ctx.arc(cx + p.pc1 * scale, cy - p.pc2 * scale, 4, 0, Math.PI * 2);
      ctx.fill();
    });

    // v1 and v2 vectors
    ctx.strokeStyle = "#2563eb";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + 120, cy);
    ctx.stroke();
    ctx.fillStyle = "#2563eb";
    ctx.fillText("v1 (PC1)", cx + 75, cy - 8);

    ctx.strokeStyle = "#7c3aed";
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx, cy - 85);
    ctx.stroke();
    ctx.fillStyle = "#7c3aed";
    ctx.fillText("v2 (PC2)", cx + 8, cy - 75);
  }

  async function runEigen() {
    showBanner("loading", "Calculating eigenvalues and eigenvectors with numpy.linalg.eigh()...");
    try {
      const res = await fetch("/api/eigen", { method: "POST" });
      const data = await res.json();
      if (data.status !== "success") throw new Error(data.message);
      renderEigen(data, data.direction_points);
      setPipelineStep(4, "done");
      showBanner("success", "Eigenvalues & eigenvectors calculated and sorted descending.");
    } catch (err) {
      showBanner("error", err.message);
    }
  }

  // --------------------------------------------------------------------------
  // 5. Render PCA & Explained Variance Chart
  // --------------------------------------------------------------------------
  function renderPCA(pca, fallbacks) {
    $("pca-live-container").innerHTML = `
      <p class="small-desc">
        <strong>2D Dimensionality Reduction:</strong> PC1 + PC2 retain <strong>${pca.retained_variance_2d.toFixed(2)}%</strong>
        of total customer variance on the currently loaded dataset.
      </p>
      <table class="data-table compact-table">
        <thead>
          <tr>
            <th>Component</th>
            <th>Variance Explained</th>
            <th>Cumulative Variance</th>
          </tr>
        </thead>
        <tbody>
          ${pca.components_summary
            .map(
              (c) => `
            <tr>
              <td><strong>${escapeHtml(c.component)}</strong></td>
              <td>${c.variance_pct.toFixed(2)}%</td>
              <td>${c.cumulative_pct.toFixed(2)}%</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    $("pca-scores-tbody").innerHTML = pca.projected_records
      .map(
        (r) => `
      <tr>
        <td><strong>${escapeHtml(r.customer_id)}</strong></td>
        <td>${r.pc1 >= 0 ? "+" : ""}${r.pc1.toFixed(4)}</td>
        <td>${r.pc2 >= 0 ? "+" : ""}${r.pc2.toFixed(4)}</td>
        <td>${r.pc3 >= 0 ? "+" : ""}${r.pc3.toFixed(4)}</td>
      </tr>`
      )
      .join("");

    renderPCAChart(pca, fallbacks);
  }

  function renderPCAChart(pca, fallbacks) {
    const emptyEl = $("pca-chart-empty");
    const canvas = $("pca-variance-chart");
    const fallbackImg = $("pca-variance-fallback");
    emptyEl.classList.add("hidden");

    if (typeof Chart === "undefined") {
      if (fallbacks && fallbacks.variance_chart_b64) {
        canvas.classList.add("hidden");
        fallbackImg.src = fallbacks.variance_chart_b64;
        fallbackImg.classList.remove("hidden");
      }
      return;
    }

    fallbackImg.classList.add("hidden");
    canvas.classList.remove("hidden");
    if (pcaVarianceChart) pcaVarianceChart.destroy();

    pcaVarianceChart = new Chart(canvas, {
      data: {
        labels: ["PC1", "PC2", "PC3"],
        datasets: [
          {
            type: "bar",
            label: "Individual Variance Explained (%)",
            data: pca.explained_pct,
            backgroundColor: ["#3b82f6", "#7c3aed", "#94a3b8"],
            borderRadius: 8,
            barPercentage: 0.55,
          },
          {
            type: "line",
            label: "Cumulative Variance (%)",
            data: pca.cumulative_pct,
            borderColor: "#0f172a",
            backgroundColor: "#0f172a",
            tension: 0.2,
            borderWidth: 2.5,
            pointRadius: 5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom" },
        },
        scales: {
          y: {
            beginAtZero: true,
            max: 105,
            title: { display: true, text: "Variance (%)" },
            grid: { color: "#e2e8f0" },
          },
        },
      },
    });
  }

  async function runPCA() {
    showBanner("loading", "Applying PCA dimensionality reduction (3D -> 2D)...");
    try {
      const res = await fetch("/api/pca", { method: "POST" });
      const data = await res.json();
      if (data.status !== "success") throw new Error(data.message);
      renderPCA(data, null);
      setPipelineStep(5, "done");
      showBanner("success", `PCA complete: Top 2 components retain ${data.retained_variance_2d.toFixed(2)}% of total variance.`);
    } catch (err) {
      showBanner("error", err.message);
    }
  }

  // --------------------------------------------------------------------------
  // 6. Render K-Means Clustering & Scatter Plot
  // --------------------------------------------------------------------------
  function renderClustering(clustering, fallbacks) {
    $("kmeans-inertia-label").textContent = `Within-cluster Inertia = ${clustering.inertia}`;

    $("live-segments-grid").innerHTML = clustering.segments
      .map(
        (seg) => `
      <div class="segment-card segment-${escapeHtml(seg.theme)}">
        <div class="segment-badge">${escapeHtml(seg.badge)}</div>
        <div class="segment-count">${seg.count} customers</div>
        <ul class="segment-metrics">
          <li><span>Average Spend:</span><strong>${escapeHtml(seg.avg_spend_k)}</strong></li>
          <li><span>Visits / Month:</span><strong>${seg.avg_visits}</strong></li>
          <li><span>Avg Basket Value:</span><strong>${escapeHtml(seg.avg_basket_display)}</strong></li>
          <li><span>Recommendation:</span><strong>${escapeHtml(seg.recommendation)}</strong></li>
        </ul>
        <p class="segment-desc">${escapeHtml(seg.description)}</p>
      </div>`
      )
      .join("");

    renderKMeansChart(clustering, fallbacks);
  }

  function renderKMeansChart(clustering, fallbacks) {
    const emptyEl = $("kmeans-chart-empty");
    const canvas = $("kmeans-scatter-chart");
    const fallbackImg = $("kmeans-scatter-fallback");
    emptyEl.classList.add("hidden");

    if (typeof Chart === "undefined") {
      if (fallbacks && fallbacks.scatter_chart_b64) {
        canvas.classList.add("hidden");
        fallbackImg.src = fallbacks.scatter_chart_b64;
        fallbackImg.classList.remove("hidden");
      }
      return;
    }

    fallbackImg.classList.add("hidden");
    canvas.classList.remove("hidden");
    if (kmeansScatterChart) kmeansScatterChart.destroy();

    const groupMeta = [
      { id: 0, label: "Low-Value Customers", color: "#3b82f6" },
      { id: 1, label: "Medium-Value Customers", color: "#7c3aed" },
      { id: 2, label: "High-Value Customers", color: "#0d9488" },
    ];

    const datasets = groupMeta.map((g) => ({
      label: g.label,
      data: clustering.scatter_points
        .filter((p) => p.cluster === g.id)
        .map((p) => ({
          x: p.pc1,
          y: p.pc2,
          customer_id: p.customer_id,
          spend: p.annual_spend,
          visits: p.visits_per_month,
        })),
      backgroundColor: g.color,
      borderColor: "#ffffff",
      borderWidth: 1,
      pointRadius: 6,
      pointHoverRadius: 8,
    }));

    datasets.push({
      label: "Cluster Centroids",
      data: clustering.centroids.map((c, idx) => ({
        x: c.pc1,
        y: c.pc2,
        customer_id: `Centroid ${idx + 1}`,
      })),
      backgroundColor: "#0f172a",
      borderColor: "#ffffff",
      borderWidth: 2,
      pointStyle: "rectRot",
      pointRadius: 9,
      pointHoverRadius: 11,
    });

    kmeansScatterChart = new Chart(canvas, {
      type: "scatter",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom" },
          tooltip: {
            callbacks: {
              label(ctx) {
                const raw = ctx.raw;
                if (raw.spend !== undefined) {
                  return `${raw.customer_id}: PC1=${raw.x.toFixed(2)}, PC2=${raw.y.toFixed(2)} | Spend=₹${raw.spend.toLocaleString("en-IN")}, Visits=${raw.visits}`;
                }
                return `${raw.customer_id}: (${raw.x.toFixed(2)}, ${raw.y.toFixed(2)})`;
              },
            },
          },
        },
        scales: {
          x: {
            title: { display: true, text: "Principal Component 1 (PC1)" },
            grid: { color: "#e2e8f0" },
          },
          y: {
            title: { display: true, text: "Principal Component 2 (PC2)" },
            grid: { color: "#e2e8f0" },
          },
        },
      },
    });
  }

  async function runClustering() {
    showBanner("loading", "Running K-Means clustering (k=3) on PCA coordinates...");
    try {
      const res = await fetch("/api/clustering", { method: "POST" });
      const data = await res.json();
      if (data.status !== "success") throw new Error(data.message);
      renderClustering(data, data.fallback_charts);
      setPipelineStep(8, "done");
      showBanner("success", "K-Means clustering complete: 3 customer segments identified.");
    } catch (err) {
      showBanner("error", err.message);
    }
  }

  // --------------------------------------------------------------------------
  // 7. Complete Interactive Analysis Pipeline (All 8 Steps)
  // --------------------------------------------------------------------------
  async function runCompleteAnalysis() {
    const runButtons = [$("btn-run-complete"), $("btn-run-nav"), $("btn-rerun-conclusion")];
    runButtons.forEach((b) => { if (b) b.disabled = true; });

    showBanner("loading", "Running complete mathematical pipeline: Standardization -> Covariance -> Eigen -> PCA -> K-Means...");
    setPipelineStep(1, "active");

    try {
      // Smooth step indicator progression while backend executes real Python math
      const stepTimer = setInterval(() => {
        const active = document.querySelector("#pipeline-tracker .pipeline-step.active");
        const nextNum = active ? Math.min(7, Number(active.dataset.step) + 1) : 2;
        setPipelineStep(nextNum, "active");
      }, 120);

      const res = await fetch("/api/analyze/complete", { method: "POST" });
      clearInterval(stepTimer);

      const data = await res.json();
      if (!res.ok || data.status !== "success") {
        throw new Error(data.message || "Complete analysis failed.");
      }

      // 1. Update summary & dataset
      currentRecords = data.dataset;
      updateSummaryCards(data.summary.total_customers, data.summary.is_synthetic);
      renderDatasetTable();

      // 2. Standardization
      renderStandardization(data.standardization);

      // 3. Covariance
      renderCovariance(data.covariance);

      // 4. Eigenvalues & Eigenvectors + Direction Plot
      const directionPoints = data.pca.projected_records.map((r) => ({ pc1: r.pc1, pc2: r.pc2 }));
      renderEigen(data.eigen, directionPoints);

      // 5. PCA
      renderPCA(data.pca, data.fallback_charts);

      // 6 & 7 & 8. K-Means Segments & Scatter Plot
      renderClustering(data.clustering, data.fallback_charts);

      setPipelineStep(8, "done");
      showBanner("success", data.message);
    } catch (err) {
      showBanner("error", err.message);
    } finally {
      runButtons.forEach((b) => { if (b) b.disabled = false; });
    }
  }

  // --------------------------------------------------------------------------
  // 8. Event Listeners & Mobile Menu
  // --------------------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", () => {
    loadDataset();

    // Mobile navbar toggle
    const navToggle = $("nav-toggle");
    const navLinks = $("nav-links");
    if (navToggle && navLinks) {
      navToggle.addEventListener("click", () => {
        const expanded = navLinks.classList.toggle("open");
        navToggle.setAttribute("aria-expanded", String(expanded));
      });
      navLinks.querySelectorAll("a").forEach((a) => {
        a.addEventListener("click", () => navLinks.classList.remove("open"));
      });
    }

    // Dataset controls
    $("search-customers").addEventListener("input", renderDatasetTable);
    $("filter-customers").addEventListener("change", renderDatasetTable);
    $("btn-generate-data").addEventListener("click", () => generateSampleData(false));
    $("btn-reset-default").addEventListener("click", () => generateSampleData(true));
    $("csv-upload-input").addEventListener("change", handleCsvUpload);

    // Individual math step buttons
    $("btn-standardize").addEventListener("click", runStandardize);
    $("btn-covariance").addEventListener("click", runCovariance);
    $("btn-eigen").addEventListener("click", runEigen);
    $("btn-pca").addEventListener("click", runPCA);
    $("btn-clustering").addEventListener("click", runClustering);

    // Run Complete Analysis buttons
    $("btn-run-complete").addEventListener("click", runCompleteAnalysis);
    $("btn-run-nav").addEventListener("click", () => {
      document.getElementById("dashboard").scrollIntoView({ behavior: "smooth" });
      runCompleteAnalysis();
    });
    $("btn-rerun-conclusion").addEventListener("click", () => {
      document.getElementById("clustering").scrollIntoView({ behavior: "smooth" });
      runCompleteAnalysis();
    });
  });
})();
