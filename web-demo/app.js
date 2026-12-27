(async function () {
  const res = await fetch("./data/bd04_bundle.json");
  if (!res.ok) {
    document.getElementById("banner-meta").textContent = "Failed to load bd04_bundle.json";
    return;
  }
  const bundle = await res.json();
  let currentStrategy = "upper";
  let currentQueryUid = (bundle.queries.find((q) => q.query_id === "q3") || bundle.queries[0]).query_uid;

  // Banner
  document.getElementById("banner-text").textContent = bundle.meta.banner;
  document.getElementById("banner-meta").textContent =
    `Recorded: ${bundle.meta.recorded_at_utc} · ${bundle.meta.total_runs} real runs (${bundle.meta.target_over_source_ratio}x target/source)`;

  // KPI cards
  const k = bundle.kpis;
  const kpis = [
    { label: "Speedup vs Li et al. (2024)", value: `${k.speedup_vs_li2024}x`, sub: `${k.total_bd04_s}s vs ${k.total_li2024_s}s total`, cls: "" },
    { label: "Speedup vs Catalyst + AQE", value: `${k.speedup_vs_catalyst}x`, sub: `${k.total_bd04_s}s vs ${k.total_catalyst_s}s total`, cls: "accent" },
    { label: "90% CQR Interval Coverage", value: `${k.cqr_coverage_pct}%`, sub: `vs ${k.raw_coverage_pct}% uncalibrated raw`, cls: "violet" },
    { label: "Tail p95 Latency (Target)", value: `${k.p95_bd04_s}s`, sub: `vs ${k.p95_li2024_s}s Li et al. · ${k.p95_catalyst_s}s AQE`, cls: "" },
  ];
  document.getElementById("kpi-grid").innerHTML = kpis
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-label">${c.label}</div>
        <div class="kpi-value ${c.cls}">${c.value}</div>
        <div class="kpi-sub">${c.sub}</div>
      </div>`
    )
    .join("");

  // Query picker
  const sel = document.getElementById("query-select");
  bundle.queries.forEach((q) => {
    const opt = document.createElement("option");
    opt.value = q.query_uid;
    opt.textContent = `${q.featured ? "★ " : ""}${q.query_id.toUpperCase()} (${q.candidates.length} plans · fold ${q.fold})`;
    if (q.query_uid === currentQueryUid) opt.selected = true;
    sel.appendChild(opt);
  });
  sel.addEventListener("change", () => {
    currentQueryUid = sel.value;
    renderQuery();
  });

  // Strategy toggle
  document.querySelectorAll("#strategy-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#strategy-toggle .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentStrategy = btn.dataset.strategy;
      renderQuery();
    });
  });

  function renderQuery() {
    const q = bundle.queries.find((x) => x.query_uid === currentQueryUid);
    if (!q) return;
    const chosen = q.selections[currentStrategy] || q.selections.catalyst_aqe;
    const chosenPid = chosen ? chosen.plan_id : q.default_plan_id;

    // Selection summary strip
    const delta = chosen && q.default_actual_s ? chosen.actual_s - q.default_actual_s : 0;
    const deltaTxt = delta === 0 ? "0.000s (default)" : `${delta > 0 ? "+" : ""}${delta.toFixed(3)}s`;
    document.getElementById("selection-strip").innerHTML = `
      <div class="sel-box"><div class="k">Query UID</div><div class="v">${q.query_uid}</div></div>
      <div class="sel-box"><div class="k">Chosen Plan</div><div class="v">${chosenPid}</div></div>
      <div class="sel-box"><div class="k">Actual Latency</div><div class="v">${chosen ? chosen.actual_s.toFixed(3) + "s" : "n/a"}</div></div>
      <div class="sel-box"><div class="k">vs Catalyst Default</div><div class="v">${chosen ? chosen.speedup_vs_default + "x" : "n/a"} <span style="font-size:0.75rem;color:var(--muted)">(${deltaTxt})</span></div></div>
    `;

    // Interval chart scale
    const vals = [];
    q.candidates.forEach((c) => {
      if (c.actual_s != null) vals.push(c.actual_s);
      if (currentStrategy === "upper" || currentStrategy === "median") {
        if (c.aff_upper_s != null) vals.push(c.aff_upper_s);
      } else {
        if (c.cqr_upper_s != null) vals.push(c.cqr_upper_s);
      }
    });
    const maxVal = Math.max(...vals, 1.0) * 1.05;
    const pct = (v) => Math.max(0, Math.min(100, (v / maxVal) * 100));

    document.getElementById("interval-chart").innerHTML = q.candidates
      .map((c) => {
        const useAff = currentStrategy === "upper" || currentStrategy === "median";
        const lo = useAff ? c.aff_lower_s : c.cqr_lower_s;
        const med = currentStrategy === "li2024" ? c.li2024_pred_s : (useAff ? c.aff_median_s : c.cqr_median_s);
        const hi = useAff ? c.aff_upper_s : c.cqr_upper_s;
        const isChosen = c.plan_id === chosenPid;
        const barHtml =
          currentStrategy !== "li2024" && lo != null && hi != null
            ? `<div class="iv-bar ${isChosen ? "chosen" : ""}" style="left:${pct(lo)}%;width:${Math.max(1.2, pct(hi) - pct(lo))}%"></div>`
            : "";
        const medHtml = med != null ? `<div class="iv-med" style="left:${pct(med)}%" title="Predicted median: ${med}s"></div>` : "";
        const actHtml = c.actual_s != null ? `<div class="iv-actual" style="left:${pct(c.actual_s)}%" title="Actual Spark: ${c.actual_s}s"></div>` : "";
        return `
          <div class="iv-row">
            <div class="iv-label" title="${c.hintset_aliases.join(", ")}">${isChosen ? "▶ " : ""}${c.plan_id.slice(0, 8)} ${c.is_default ? "(def)" : ""}</div>
            <div class="iv-track">${barHtml}${medHtml}${actHtml}</div>
            <div class="iv-stat">${c.actual_s != null ? c.actual_s.toFixed(2) + "s" : "n/a"}</div>
          </div>`;
      })
      .join("");

    // Candidates table
    document.getElementById("candidates-tbody").innerHTML = q.candidates
      .map((c) => {
        const isChosen = c.plan_id === chosenPid;
        const useAff = currentStrategy === "upper" || currentStrategy === "median";
        const predStr =
          currentStrategy === "li2024"
            ? `${c.li2024_pred_s != null ? c.li2024_pred_s.toFixed(2) + "s" : "n/a"} (point)`
            : `[${(useAff ? c.aff_lower_s : c.cqr_lower_s)?.toFixed(2) ?? "—"}, ${(useAff ? c.aff_median_s : c.cqr_median_s)?.toFixed(2) ?? "—"}, ${(useAff ? c.aff_upper_s : c.cqr_upper_s)?.toFixed(2) ?? "—"}]s`;
        const stBadge =
          c.status === "ok"
            ? `<span class="badge ok">ok</span>`
            : c.status === "timeout"
            ? `<span class="badge warn">timeout</span>`
            : `<span class="badge bad">failed</span>`;
        const roleBadges =
          (isChosen ? `<span class="badge chosen">CHOSEN</span>` : "") +
          (c.is_default ? `<span class="badge def">DEFAULT</span>` : "");
        return `
          <tr class="${isChosen ? "chosen-row" : ""} ${c.status !== "ok" ? "failed-row" : ""}">
            <td class="mono">${c.plan_id}</td>
            <td class="mono">${c.hintset_aliases.join(", ")}</td>
            <td class="mono">${c.joins}</td>
            <td class="mono">${predStr}</td>
            <td class="mono">${c.actual_s != null ? c.actual_s.toFixed(3) : "n/a"}</td>
            <td>${stBadge}</td>
            <td>${roleBadges || "—"}</td>
          </tr>`;
      })
      .join("");
  }
  renderQuery();

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Shared Chart.js defaults
  Chart.defaults.color = "#93a4c7";
  Chart.defaults.borderColor = "#243255";

  // Exp1/2 Chart + Table
  new Chart(document.getElementById("chart-exp12"), {
    type: "bar",
    data: {
      labels: bundle.exp12_summary.map((r) => r.method),
      datasets: [
        { label: "Median Q-error", data: bundle.exp12_summary.map((r) => r.median_qerror), backgroundColor: "#38bdf8" },
        { label: "P90 Q-error", data: bundle.exp12_summary.map((r) => r.p90_qerror), backgroundColor: "#a78bfa" },
        { label: "90% Coverage (%)", data: bundle.exp12_summary.map((r) => (r.coverage != null ? +(r.coverage * 100).toFixed(1) : null)), backgroundColor: "#34d399" },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });
  document.getElementById("table-exp12").innerHTML = `
    <thead><tr><th>Method</th><th>Plans</th><th>Med Q-err</th><th>P90 Q-err</th><th>P99 Q-err</th><th>Coverage</th><th>Mean Log-Width</th></tr></thead>
    <tbody>${bundle.exp12_summary
      .map(
        (r) => `<tr>
          <td class="mono">${r.method}</td><td class="mono">${r.n_plans}</td>
          <td class="mono">${r.median_qerror}</td><td class="mono">${r.p90_qerror}</td>
          <td class="mono">${r.p99_qerror}</td>
          <td class="mono">${r.coverage != null ? (r.coverage * 100).toFixed(1) + "%" : "n/a"}</td>
          <td class="mono">${r.mean_log_width ?? "n/a"}</td>
        </tr>`
      )
      .join("")}</tbody>`;

  // Exp3 Chart + Table
  const exp3Methods = [...new Set(bundle.exp3_summary.map((r) => r.method))];
  const colors = ["#38bdf8", "#34d399", "#fbbf24", "#a78bfa", "#fb7185"];
  new Chart(document.getElementById("chart-exp3"), {
    type: "bar",
    data: {
      labels: bundle.exp3_summary.map((r) => `${r.method} (K=${r.K})`),
      datasets: [
        { label: "Target Median Q-error", data: bundle.exp3_summary.map((r) => r.median_qerror), backgroundColor: bundle.exp3_summary.map((r) => colors[exp3Methods.indexOf(r.method) % colors.length]) },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });
  document.getElementById("table-exp3").innerHTML = `
    <thead><tr><th>Method</th><th>Requested K</th><th>Med Q-err</th><th>Coverage</th><th>Guarantee</th></tr></thead>
    <tbody>${bundle.exp3_summary
      .map(
        (r) => `<tr>
          <td class="mono">${r.method}</td><td class="mono">${r.K}</td>
          <td class="mono">${r.median_qerror}</td>
          <td class="mono">${r.coverage != null ? (r.coverage * 100).toFixed(1) + "%" : "n/a"}</td>
          <td class="mono">${r.guarantee === null ? "n/a" : String(r.guarantee)}</td>
        </tr>`
      )
      .join("")}</tbody>`;

  // Exp4 Chart + Table
  new Chart(document.getElementById("chart-exp4"), {
    type: "bar",
    data: {
      labels: bundle.exp4_summary.map((r) => `${r.method} (${r.rule})`),
      datasets: [
        { label: "Total Target Latency (s)", data: bundle.exp4_summary.map((r) => r.total_s), backgroundColor: bundle.exp4_summary.map((r) => (r.method === "li2024" ? "#fb7185" : r.method === "few_shot_affine" && r.rule === "upper" ? "#34d399" : "#38bdf8")) },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });
  document.getElementById("table-exp4").innerHTML = `
    <thead><tr><th>Method</th><th>Rule</th><th>K</th><th>Total (s)</th><th>p95 (s)</th><th>vs AQE</th><th>vs Li et al.</th><th>Regressions</th></tr></thead>
    <tbody>${bundle.exp4_summary
      .map(
        (r) => `<tr>
          <td class="mono">${r.method}</td><td class="mono">${r.rule}</td><td class="mono">${r.K}</td>
          <td class="mono">${r.total_s}</td><td class="mono">${r.p95_s}</td>
          <td class="mono">${r.speedup_vs_catalyst}x</td><td class="mono">${r.speedup_vs_li2024}x</td>
          <td class="mono">${r.regressions}</td>
        </tr>`
      )
      .join("")}</tbody>`;

  // Exp5 Table
  document.getElementById("table-exp5").innerHTML = `
    <thead><tr><th>Comparison</th><th>Metric</th><th>Diff</th><th>95% CI</th><th>n</th><th>p</th><th>p_holm</th><th>r</th></tr></thead>
    <tbody>${bundle.exp5_tests
      .map(
        (r) => `<tr>
          <td class="mono">${r.comparison}</td><td class="mono">${r.metric}</td>
          <td class="mono">${r.diff}</td>
          <td class="mono">[${r.ci_low}, ${r.ci_high}]</td>
          <td class="mono">${r.n_pairs}</td>
          <td class="mono">${r.p_value}</td><td class="mono">${r.p_holm}</td>
          <td class="mono">${r.effect_size}</td>
        </tr>`
      )
      .join("")}</tbody>`;

  // HW profile strip & honest notes
  const src = bundle.meta.source;
  const tgt = bundle.meta.target;
  document.getElementById("hw-strip").innerHTML = `
    <div class="sel-box"><div class="k">Source (${src.alloc_id})</div><div class="v">${src.runs} runs · med ${src.median_latency_s}s</div><div class="kpi-sub">${src.spec}</div></div>
    <div class="sel-box"><div class="k">Target (${tgt.alloc_id})</div><div class="v">${tgt.runs} runs · med ${tgt.median_latency_s}s</div><div class="kpi-sub">${tgt.spec}</div></div>
  `;
  document.getElementById("notes-list").innerHTML = bundle.meta.honest_notes.map((n) => `<li>${n}</li>`).join("");
})();
