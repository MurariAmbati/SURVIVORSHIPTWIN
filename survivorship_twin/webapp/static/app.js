/* ═══════════════════════════════════════════════════════════
   SurvivorshipTwin — Web App JavaScript
   SPA that talks to the FastAPI REST API (/api/v1/*)
   ═══════════════════════════════════════════════════════════ */

// ── State ─────────────────────────────────────────────────
let API_BASE = localStorage.getItem("st_api") || "http://localhost:8000";
let twinData = null;
let currentPage = "overview";

// ── Init ──────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  setupNav();
  applyTheme(localStorage.getItem("st_theme") || "light");
  loadTwin();
});

// ── Navigation ────────────────────────────────────────────
function setupNav() {
  document.querySelectorAll("#nav-links a").forEach(a => {
    a.addEventListener("click", e => {
      e.preventDefault();
      document.querySelectorAll("#nav-links a").forEach(x => x.classList.remove("active"));
      a.classList.add("active");
      currentPage = a.dataset.page;
      document.getElementById("page-title").textContent = a.textContent;
      renderPage();
      // close mobile sidebar
      document.getElementById("sidebar").classList.remove("open");
    });
  });
}

function toggleSidebar() {
  document.getElementById("sidebar").classList.toggle("open");
}

// ── Settings ──────────────────────────────────────────────
function showSettings() {
  document.getElementById("api-url").value = API_BASE;
  document.getElementById("theme-select").value =
    localStorage.getItem("st_theme") || "light";
  document.getElementById("settings-modal").style.display = "flex";
}
function closeSettings() {
  document.getElementById("settings-modal").style.display = "none";
}
function saveSettings() {
  API_BASE = document.getElementById("api-url").value.replace(/\/+$/, "");
  localStorage.setItem("st_api", API_BASE);
  const theme = document.getElementById("theme-select").value;
  localStorage.setItem("st_theme", theme);
  applyTheme(theme);
  closeSettings();
}
function applyTheme(t) {
  document.documentElement.setAttribute("data-theme", t);
}

// ── API ───────────────────────────────────────────────────
async function api(path, body = null) {
  const opts = { headers: { "Content-Type": "application/json" } };
  if (body !== null) { opts.method = "POST"; opts.body = JSON.stringify(body); }
  const rsp = await fetch(`${API_BASE}${path}`, opts);
  if (!rsp.ok) throw new Error(`${rsp.status}: ${await rsp.text()}`);
  return rsp.json();
}

async function loadTwin() {
  const pid = document.getElementById("pid").value.trim() || "TWIN-001";
  document.getElementById("patient-badge").textContent = pid;
  setStatus("loading");
  showLoading(true);
  try {
    const rsp = await api(`/api/v1/twin/${encodeURIComponent(pid)}`);
    twinData = rsp.data;
    setStatus("ok");
    renderPage();
  } catch (e) {
    console.error(e);
    setStatus("error", e.message);
    document.getElementById("content").innerHTML =
      `<div class="card" style="text-align:center;padding:40px">
        <h3 style="color:var(--red)">Connection Error</h3>
        <p style="margin:12px 0;color:var(--muted)">${esc(e.message)}</p>
        <p style="font-size:13px;color:var(--muted)">
          Make sure the API server is running:<br>
          <code style="background:var(--bg);padding:4px 8px;border-radius:6px">
            survivorship-twin api --port 8000
          </code>
        </p>
      </div>`;
  }
}

function setStatus(state, msg) {
  const dot = document.getElementById("status-dot");
  const txt = document.getElementById("status-text");
  dot.className = "status-dot";
  if (state === "ok") { txt.textContent = "Connected"; }
  else if (state === "loading") { txt.textContent = "Loading…"; }
  else { dot.classList.add("error"); txt.textContent = msg || "Error"; }
}

function showLoading(show) {
  const el = document.getElementById("loading");
  if (el) el.classList.toggle("hidden", !show);
}

// ── Page Renderer ─────────────────────────────────────────
function renderPage() {
  showLoading(false);
  if (!twinData) return;
  const d = twinData;
  const c = document.getElementById("content");
  const renderers = {
    overview: renderOverview,
    clinical: renderClinical,
    patient: renderPatient,
    equity: renderEquity,
    infra: renderInfra,
    ml: renderML,
    outcomes: renderOutcomes,
    wearables: renderWearables,
    api: renderAPIExplorer,
  };
  (renderers[currentPage] || renderOverview)(c, d);
}

// ── Helpers ───────────────────────────────────────────────
function esc(s) { const d = document.createElement("div"); d.textContent = s; return d.innerHTML; }
function fmt(v, decimals = 1) {
  if (v == null) return "—";
  return typeof v === "number" ? v.toFixed(decimals) : String(v);
}
function pct(v) { return v != null ? (v * 100).toFixed(1) + "%" : "—"; }

function card(title, bodyHtml, opts = {}) {
  const cls = opts.class ? ` ${opts.class}` : "";
  return `<div class="card${cls}">${title ? `<h3>${esc(title)}</h3>` : ""}${bodyHtml}</div>`;
}

function metric(label, value, sub) {
  return card(label, `<div class="value">${esc(String(value))}</div>${sub ? `<div class="sub">${esc(sub)}</div>` : ""}`);
}

function badge(text, color = "blue") {
  return `<span class="badge badge-${color}">${esc(text)}</span>`;
}

function kvRows(obj) {
  return Object.entries(obj)
    .map(([k, v]) => `<div class="kv-row"><span class="kv-key">${esc(k)}</span><span class="kv-val">${esc(String(v))}</span></div>`)
    .join("");
}

function miniTable(headers, rows) {
  let h = `<table class="mini"><thead><tr>${headers.map(h => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>`;
  for (const row of rows) {
    h += `<tr>${row.map(c => `<td>${esc(String(c))}</td>`).join("")}</tr>`;
  }
  return h + "</tbody></table>";
}

function chartDiv(id) { return `<div id="${id}" class="chart-container"></div>`; }

function plotAfter(id, data, layout) {
  requestAnimationFrame(() => {
    const el = document.getElementById(id);
    if (!el) return;
    const base = {
      font: { family: "Inter" }, paper_bgcolor: "transparent", plot_bgcolor: "transparent",
      margin: { t: 30, r: 20, b: 40, l: 50 }, showlegend: false
    };
    Plotly.newPlot(el, data, { ...base, ...layout }, { responsive: true, displayModeBar: false });
  });
}

// ═══════════════════════════════════════════════════════════
//  PAGE: OVERVIEW
// ═══════════════════════════════════════════════════════════
function renderOverview(c, d) {
  const arc = d.recovery_arc || {};
  const qol = d.qol || {};
  const ae = d.adverse_events || {};

  c.innerHTML = `
    <div class="grid grid-4">
      ${metric("Recovery Score", fmt(arc.current_score, 0), "out of 100")}
      ${metric("Risk Tier", arc.risk_tier || "Moderate", "")}
      ${metric("QoL Global", fmt((qol.physical || 50) * 0.8 + (qol.emotional || 50) * 0.2, 0), "/100")}
      ${metric("Toxicity Burden", fmt(ae.burden, 1), ae.n_events ? ae.n_events + " events" : "")}
    </div>
    <div class="section-title">Recovery Trajectory</div>
    <div class="grid grid-2">
      <div class="card">${chartDiv("recovery-chart")}</div>
      <div class="card">${chartDiv("qol-spider")}</div>
    </div>
    <div class="section-title">Side-Effect Overview</div>
    <div class="card">${chartDiv("ae-bar")}</div>
  `;

  // Recovery trajectory chart
  const traj = arc.trajectory || [];
  if (traj.length) {
    plotAfter("recovery-chart",
      [{ y: traj, mode: "lines+markers", line: { color: "#3b82f6", width: 2 },
         marker: { size: 4, color: "#3b82f6" }, fill: "tozeroy",
         fillcolor: "rgba(59,130,246,0.08)" }],
      { yaxis: { title: "Score", range: [0, 100] }, xaxis: { title: "Time Point" } }
    );
  }

  // QoL spider
  const qolKeys = Object.keys(qol).filter(k => typeof qol[k] === "number");
  if (qolKeys.length > 2) {
    plotAfter("qol-spider",
      [{ type: "scatterpolar", r: qolKeys.map(k => qol[k]),
         theta: qolKeys, fill: "toself",
         fillcolor: "rgba(16,185,129,0.12)", line: { color: "#10b981" } }],
      { polar: { radialaxis: { visible: true, range: [0, 100] } } }
    );
  }

  // AE bar
  const graded = ae.graded_events || [];
  if (graded.length) {
    plotAfter("ae-bar",
      [{ type: "bar", x: graded.map(e => e.term || e.name || "?"),
         y: graded.map(e => e.grade || 0),
         marker: { color: graded.map(e => e.grade >= 3 ? "#ef4444" : e.grade >= 2 ? "#f59e0b" : "#10b981") } }],
      { yaxis: { title: "Grade", dtick: 1 }, xaxis: { title: "Event" } }
    );
  }
}

// ═══════════════════════════════════════════════════════════
//  PAGE: CLINICAL & GENOMICS
// ═══════════════════════════════════════════════════════════
function renderClinical(c, d) {
  const gen = d.genomics || {};
  const pgx = d.pharmacogenomics || {};
  const bio = d.biomarkers || {};
  const com = d.comorbidity || {};
  const rad = d.radiomics || {};
  const path = d.digital_pathology || {};
  const trials = d.clinical_trials || {};
  const ae = d.adverse_events || {};

  c.innerHTML = `
    <div class="section-title">Genomics</div>
    <div class="grid grid-3">
      ${metric("PRS", fmt(gen.prs, 3), "Polygenic Risk")}
      ${metric("TMB", fmt(gen.tmb, 1), "mut/Mb")}
      ${metric("MSI", gen.msi_status || "—", "")}
    </div>

    <div class="section-title">Pharmacogenomics</div>
    <div class="grid grid-3">
      ${metric("Gene", pgx.gene || "CYP2D6", "")}
      ${metric("Phenotype", pgx.phenotype || "—", pgx.diplotype || "")}
      ${metric("Activity", fmt(pgx.activity_score, 2), "")}
    </div>

    <div class="section-title">Biomarkers</div>
    <div class="grid grid-2">
      <div class="card">
        <h3>Trend</h3>
        ${chartDiv("bio-trend")}
      </div>
      <div class="card">
        ${kvRows({ "NLR": fmt(bio.nlr, 2), "SII": fmt(bio.sii, 1), "Alert": bio.alert || "—" })}
      </div>
    </div>

    <div class="section-title">Comorbidity & Frailty</div>
    <div class="grid grid-2">
      ${metric("Charlson", fmt(com.charlson, 0), "Comorbidity Index")}
      ${metric("Frailty", fmt(com.frailty, 2), "Index")}
    </div>

    <div class="section-title">Imaging & Pathology</div>
    <div class="grid grid-3">
      ${metric("Radiomics", rad.n_features || "—", "Features extracted")}
      ${metric("TIL Score", fmt(path.til_score, 2), path.til_category || "")}
      ${metric("Cells", fmt(path.total_cells, 0), "Detected")}
    </div>

    <div class="section-title">Clinical Trials</div>
    <div class="card">
      ${trials.eligible != null
        ? kvRows({ Eligible: trials.eligible ? "Yes" : "No", Score: fmt(trials.score, 2) })
        : "<p style='color:var(--muted)'>No trial data</p>"}
    </div>

    <div class="section-title">Adverse Events</div>
    <div class="card">
      ${ae.graded_events && ae.graded_events.length
        ? miniTable(["Event", "Grade"], ae.graded_events.map(e => [e.term || "—", e.grade || 0]))
        : "<p style='color:var(--muted)'>No AE data</p>"}
    </div>
  `;

  // Bio trend chart
  const trend = bio.trend || bio.smoothed || [];
  if (trend.length) {
    plotAfter("bio-trend",
      [{ y: trend, mode: "lines+markers", line: { color: "#8b5cf6", width: 2 },
         marker: { size: 4 } }],
      { yaxis: { title: bio.marker || "Value" }, xaxis: { title: "Timepoint" } }
    );
  }
}

// ═══════════════════════════════════════════════════════════
//  PAGE: PATIENT WELLNESS
// ═══════════════════════════════════════════════════════════
function renderPatient(c, d) {
  const sym = d.symptoms || {};
  const mh = d.mental_health || {};
  const nut = d.nutrition || {};
  const pa = d.physical_activity || {};
  const slp = d.sleep || {};
  const pal = d.palliative || {};
  const sex = d.sexual_health || {};

  c.innerHTML = `
    <div class="section-title">Symptom Management (ESAS)</div>
    <div class="grid grid-2">
      <div class="card">${chartDiv("esas-radar")}</div>
      <div class="card">
        <h3>Symptom Burden</h3>
        ${kvRows(typeof sym.burden === "object" ? sym.burden : { "Total Burden": fmt(sym.burden, 1) })}
      </div>
    </div>

    <div class="section-title">Mental Health</div>
    <div class="grid grid-4">
      ${metric("Distress", fmt(mh.distress_score || mh.distress, 0), "/10")}
      ${metric("PHQ-9", fmt(mh.phq9_total || mh.phq9, 0), mh.phq9_severity || "")}
      ${metric("GAD-7", fmt(mh.gad7_total || mh.gad7, 0), mh.gad7_severity || "")}
      ${metric("Resilience", fmt(mh.resilience, 1), "")}
    </div>

    <div class="section-title">Nutrition</div>
    <div class="grid grid-3">
      ${metric("PG-SGA", fmt(nut.pgsga, 0), nut.pgsga_category || "")}
      ${metric("Calories", fmt(nut.calories, 0), "kcal/day target")}
      ${metric("Protein", fmt(nut.protein, 0), "g/day target")}
    </div>

    <div class="section-title">Physical Activity</div>
    <div class="grid grid-3">
      ${metric("Weekly Min", fmt(pa.total_minutes || (pa.weekly && pa.weekly.moderate), 0), "moderate+")}
      ${metric("VO2max", fmt(pa.vo2max, 1), "mL/kg/min")}
      ${metric("6MWT", fmt(pa.six_min_walk, 0), "meters")}
    </div>

    <div class="section-title">Sleep & Palliative</div>
    <div class="grid grid-3">
      ${metric("Sleep Score", fmt(slp.efficiency || slp.score, 0), "")}
      ${metric("SPICT", pal.spict_triggered ? badge("Triggered", "red") : badge("Clear", "green"), "")}
      ${metric("PPS", fmt(pal.pps, 0), "/100")}
    </div>

    <div class="section-title">Sexual Health</div>
    <div class="card">
      ${sex.fertility_risk ? kvRows(typeof sex.fertility_risk === "object" ? sex.fertility_risk : { risk: sex.fertility_risk }) : "<p style='color:var(--muted)'>Not assessed</p>"}
    </div>
  `;

  // ESAS radar
  const symKeys = Object.keys(sym.scores || sym).filter(k => k !== "burden" && typeof (sym.scores || sym)[k] === "number");
  if (symKeys.length > 2) {
    const vals = sym.scores || sym;
    plotAfter("esas-radar",
      [{ type: "scatterpolar", r: symKeys.map(k => vals[k]),
         theta: symKeys, fill: "toself",
         fillcolor: "rgba(239,68,68,0.1)", line: { color: "#ef4444" } }],
      { polar: { radialaxis: { visible: true, range: [0, 10] } } }
    );
  }
}

// ═══════════════════════════════════════════════════════════
//  PAGE: HEALTH EQUITY
// ═══════════════════════════════════════════════════════════
function renderEquity(c, d) {
  const sdoh = d.social_determinants || {};
  const fin = d.financial_toxicity || {};
  const eq = d.health_equity || {};
  const read = d.readability || {};
  const cult = d.cultural_context || {};

  c.innerHTML = `
    <div class="section-title">Social Determinants (AHCHRSN)</div>
    <div class="card">
      ${sdoh.needs ? kvRows(sdoh.needs) : sdoh.screening ? kvRows(sdoh.screening) : kvRows(sdoh)}
    </div>

    <div class="section-title">Financial Toxicity (COST)</div>
    <div class="grid grid-2">
      ${metric("COST Score", fmt(fin.cost_score || fin.score, 0), fin.risk_level || "")}
      <div class="card">
        ${fin.interventions ? `<h3>Interventions</h3><ul style="font-size:13px;padding-left:18px">`
          + (Array.isArray(fin.interventions) ? fin.interventions : []).map(i => `<li>${esc(i)}</li>`).join("") + `</ul>`
        : kvRows(fin)}
      </div>
    </div>

    <div class="section-title">Health Disparities</div>
    <div class="grid grid-2">
      <div class="card">${chartDiv("disparity-chart")}</div>
      <div class="card">
        <h3>Fairness Audit</h3>
        ${eq.fairness ? kvRows(typeof eq.fairness === "object" ? eq.fairness : { score: eq.fairness }) : "<p style='color:var(--muted)'>No data</p>"}
      </div>
    </div>

    <div class="section-title">Language & Culture</div>
    <div class="grid grid-2">
      <div class="card">
        <h3>Readability</h3>
        ${read ? kvRows(typeof read === "object" ? read : { score: read }) : "—"}
      </div>
      <div class="card">
        <h3>Cultural Context</h3>
        ${cult ? kvRows(typeof cult === "object" ? cult : { context: cult }) : "—"}
      </div>
    </div>
  `;

  // Disparity bar chart
  const disp = eq.disparity || {};
  if (disp.group_means || disp.means) {
    const means = disp.group_means || disp.means;
    const groups = Object.keys(means);
    plotAfter("disparity-chart",
      [{ type: "bar", x: groups, y: groups.map(g => means[g]),
         marker: { color: "#6366f1" } }],
      { yaxis: { title: eq.metric || "Score" } }
    );
  }
}

// ═══════════════════════════════════════════════════════════
//  PAGE: INFRASTRUCTURE
// ═══════════════════════════════════════════════════════════
function renderInfra(c, d) {
  const fed = d.federated || {};
  const priv = d.privacy || {};
  const inter = d.interoperability || {};
  const cds = d.notifications || {};
  const aud = d.audit || {};

  c.innerHTML = `
    <div class="section-title">Federated Learning</div>
    <div class="grid grid-3">
      ${metric("Aggregation", fed.aggregation || "FedAvg", "")}
      ${metric("Sites", fed.sites || "—", "")}
      ${metric("Heterogeneity", fmt(fed.heterogeneity_kl || (fed.heterogeneity && fed.heterogeneity.mean), 3), "KL div")}
    </div>

    <div class="section-title">Privacy & Compliance</div>
    <div class="grid grid-2">
      <div class="card">
        <h3>De-identification</h3>
        ${kvRows(typeof priv === "object" ? priv : { method: priv })}
      </div>
      <div class="card">
        <h3>Audit & Compliance</h3>
        ${aud.compliance ? kvRows(aud.compliance) : kvRows(aud)}
      </div>
    </div>

    <div class="section-title">Interoperability</div>
    <div class="grid grid-2">
      <div class="card">
        <h3>FHIR Resources</h3>
        ${inter.fhir_patient ? kvRows(typeof inter.fhir_patient === "object" ? inter.fhir_patient : { resource: inter.fhir_patient }) : "—"}
      </div>
      <div class="card">
        <h3>CDS Hooks</h3>
        ${cds.hooks ? `<ul style="font-size:13px;padding-left:18px">${(Array.isArray(cds.hooks) ? cds.hooks : []).map(h => `<li>${esc(h)}</li>`).join("")}</ul>` : kvRows(cds)}
      </div>
    </div>
  `;
}

// ═══════════════════════════════════════════════════════════
//  PAGE: ML / AI
// ═══════════════════════════════════════════════════════════
function renderML(c, d) {
  const causal = d.causal || {};
  const temporal = d.temporal || {};
  const rl = d.reinforcement || {};
  const gen = d.generative || {};
  const tl = d.transfer_learning || {};
  const unc = d.uncertainty || {};
  const kg = d.knowledge_graph || {};
  const mm = d.multimodal || {};

  c.innerHTML = `
    <div class="section-title">Causal Inference</div>
    <div class="grid grid-3">
      ${metric("ATE", fmt(causal.ate_estimate || (causal.ate && causal.ate.estimate), 3), "")}
      ${metric("CI Lower", fmt(causal.ci_lower || (causal.ate && causal.ate.ci_lower), 3), "")}
      ${metric("CI Upper", fmt(causal.ci_upper || (causal.ate && causal.ate.ci_upper), 3), "")}
    </div>

    <div class="section-title">Temporal & Change-Point</div>
    <div class="grid grid-2">
      <div class="card">${chartDiv("cp-chart")}</div>
      <div class="card">
        ${kvRows({
          "Change Points": Array.isArray(temporal.changepoints) ? temporal.changepoints.join(", ") : (temporal.changepoints || "—"),
          "RL Reward": fmt(rl.reward, 2)
        })}
      </div>
    </div>

    <div class="section-title">Generative & Transfer</div>
    <div class="grid grid-3">
      ${metric("Synthetic Quality", fmt(gen.utility || (gen.quality && gen.quality.utility), 2), "")}
      ${metric("Privacy Score", fmt(gen.privacy || (gen.quality && gen.quality.privacy), 2), "")}
      ${metric("Transfer Δ", fmt(tl.delta || (tl.negative_transfer && tl.negative_transfer.delta), 3), "")}
    </div>

    <div class="section-title">Uncertainty & Knowledge Graph</div>
    <div class="grid grid-2">
      <div class="card">
        <h3>Calibration</h3>
        ${unc.calibration ? kvRows(typeof unc.calibration === "object" ? unc.calibration : { ece: unc.calibration }) : "—"}
      </div>
      <div class="card">
        <h3>Knowledge Graph</h3>
        ${kvRows({ Nodes: kg.nodes || "—", Shortest: Array.isArray(kg.path) ? kg.path.join(" → ") : (kg.path || "—") })}
      </div>
    </div>

    <div class="section-title">Multimodal Fusion</div>
    <div class="card">${chartDiv("modal-chart")}</div>
  `;

  // Change-point chart
  if (temporal.series && temporal.series.length) {
    plotAfter("cp-chart",
      [{ y: temporal.series, mode: "lines", line: { color: "#6366f1" } }],
      { yaxis: { title: "Value" }, xaxis: { title: "Time" } }
    );
  }

  // Modality contributions pie
  const contribs = mm.contributions || {};
  const modKeys = Object.keys(contribs);
  if (modKeys.length) {
    plotAfter("modal-chart",
      [{ type: "pie", labels: modKeys, values: modKeys.map(k => contribs[k]),
         marker: { colors: ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"] } }],
      {}
    );
  }
}

// ═══════════════════════════════════════════════════════════
//  PAGE: OUTCOMES
// ═══════════════════════════════════════════════════════════
function renderOutcomes(c, d) {
  const ce = d.cost_effectiveness || {};
  const surv = d.survival || {};
  const nlp = d.nlp || {};

  c.innerHTML = `
    <div class="section-title">Cost-Effectiveness</div>
    <div class="grid grid-3">
      ${metric("QALY", fmt(ce.qaly || (ce.total_qaly), 2), "")}
      ${metric("ICER", ce.icer ? "$" + fmt(ce.icer, 0) : "—", "/QALY")}
      ${metric("Budget Impact", ce.budget_net ? "$" + fmt(ce.budget_net, 0) : "—", "")}
    </div>

    <div class="section-title">Survival Analysis</div>
    <div class="grid grid-2">
      <div class="card">${chartDiv("surv-chart")}</div>
      <div class="card">
        ${kvRows({
          "RMST": fmt(surv.rmst, 1) + " months",
          "Cure Fraction": pct(surv.cure_fraction),
          "5yr Cure Prob": pct(surv.cure_prob_5yr)
        })}
      </div>
    </div>

    <div class="section-title">NLP Entity Extraction</div>
    <div class="card">
      ${nlp.entities && nlp.entities.length
        ? miniTable(["Entity", "Label", "Negated"],
            nlp.entities.map(e => [e.text || "—", e.label || "—", e.negated ? "Yes" : "No"]))
        : "<p style='color:var(--muted)'>No entities extracted</p>"}
    </div>

    <div class="section-title">Clinical Sections</div>
    <div class="card">
      ${nlp.sections && nlp.sections.length
        ? `<div style="display:flex;flex-wrap:wrap;gap:6px">${nlp.sections.map(s => badge(s, "purple")).join("")}</div>`
        : "<p style='color:var(--muted)'>—</p>"}
    </div>
  `;

  // Budget impact chart
  const bi = ce.budget_impact || [];
  if (bi.length) {
    const years = bi.map((_, i) => `Year ${i + 1}`);
    const vals = bi.map(b => typeof b === "object" ? (b.net || b.incremental || 0) : b);
    plotAfter("surv-chart",
      [{ type: "bar", x: years, y: vals, marker: { color: "#14b8a6" } }],
      { yaxis: { title: "$", tickformat: ",.0f" } }
    );
  }
}

// ═══════════════════════════════════════════════════════════
//  PAGE: WEARABLES
// ═══════════════════════════════════════════════════════════
function renderWearables(c, d) {
  const w = d.wearables || {};
  const vitals = w.vitals || {};
  const act = w.activity || {};
  const slp = w.sleep || {};
  const hrv = w.hrv || {};
  const af = w.af_risk || {};
  const cardio = w.cardiotoxicity || {};

  c.innerHTML = `
    <div class="section-title">Vital Signs</div>
    <div class="grid grid-3">
      ${metric("Heart Rate", fmt(vitals.mean || vitals.hr_mean, 0), "bpm")}
      ${metric("HRV (SDNN)", fmt(hrv.sdnn, 1), "ms")}
      ${metric("HRV (RMSSD)", fmt(hrv.rmssd, 1), "ms")}
    </div>

    <div class="section-title">Cardiac Monitoring</div>
    <div class="grid grid-3">
      ${metric("AF Risk", pct(af.risk || af.probability), af.category || "")}
      ${metric("Cardiotoxicity", cardio.alert ? badge("ALERT", "red") : badge("Normal", "green"), "")}
      ${metric("LVEF Δ", fmt(cardio.lvef_delta, 1), "%")}
    </div>

    <div class="section-title">Daily Activity</div>
    <div class="grid grid-2">
      <div class="card">${chartDiv("steps-chart")}</div>
      <div class="card">
        ${kvRows({
          "Total Steps": fmt(act.total_steps, 0),
          "Active Minutes": fmt(act.active_minutes, 0),
          "Sedentary Hours": fmt(act.sedentary_hours, 1),
          "Category": act.category || "—"
        })}
      </div>
    </div>

    <div class="section-title">Sleep Analysis</div>
    <div class="grid grid-2">
      <div class="card">${chartDiv("sleep-chart")}</div>
      <div class="card">
        ${kvRows({
          "Efficiency": pct(slp.efficiency),
          "Total Hours": fmt(slp.total_hours || (slp.total_minutes && slp.total_minutes / 60), 1),
          "Deep %": pct(slp.deep_pct),
          "REM %": pct(slp.rem_pct),
          "Wake Episodes": slp.wake_episodes || "—"
        })}
      </div>
    </div>
  `;

  // Steps chart
  const hourly = act.hourly_steps || [];
  if (hourly.length) {
    plotAfter("steps-chart",
      [{ type: "bar", x: hourly.map((_, i) => `${i}:00`), y: hourly,
         marker: { color: "#3b82f6" } }],
      { yaxis: { title: "Steps" }, xaxis: { title: "Hour" } }
    );
  }

  // Sleep stages chart
  const stages = slp.stages || [];
  if (stages.length) {
    const stageMap = { 0: "Wake", 1: "Light", 2: "Deep", 3: "REM" };
    plotAfter("sleep-chart",
      [{ y: stages.map(s => typeof s === "number" ? s : 1), mode: "lines",
         line: { color: "#8b5cf6", shape: "hv" }, fill: "tozeroy",
         fillcolor: "rgba(139,92,246,0.1)" }],
      { yaxis: { title: "Stage", tickvals: [0, 1, 2, 3], ticktext: ["Wake", "Light", "Deep", "REM"] } }
    );
  }
}

// ═══════════════════════════════════════════════════════════
//  PAGE: API EXPLORER
// ═══════════════════════════════════════════════════════════
function renderAPIExplorer(c) {
  const endpoints = [
    { name: "Full Digital Twin", path: "/api/v1/twin/TWIN-001", method: "GET", body: null },
    { name: "Genomics", path: "/api/v1/genomics", method: "POST",
      body: { snp_weights: { rs2981582: 0.3, rs13387042: 0.25 }, tmb: 12.5, msi_status: "MSS" } },
    { name: "Pharmacogenomics", path: "/api/v1/pharmacogenomics", method: "POST",
      body: { gene: "CYP2D6", diplotype: "*1/*4" } },
    { name: "Biomarkers", path: "/api/v1/biomarkers", method: "POST",
      body: { marker_name: "CEA", values: [3.2, 3.5, 2.8], neutrophils: 4.2, lymphocytes: 1.8, platelets: 250 } },
    { name: "Symptoms (ESAS)", path: "/api/v1/symptoms", method: "POST",
      body: { symptoms: { pain: 3, fatigue: 5, nausea: 2, anxiety: 3 } } },
    { name: "Mental Health", path: "/api/v1/mental-health", method: "POST",
      body: { distress_score: 5, phq9_answers: [1,2,1,0,1,2,1,0,1], gad7_answers: [1,2,1,0,1,2,1] } },
    { name: "Wearables", path: "/api/v1/wearables", method: "POST",
      body: { hr_values: Array(60).fill(72), rr_intervals: Array(100).fill(850),
              sleep_hr: Array(240).fill(58), sleep_movement: Array(240).fill(10),
              hourly_steps: Array(24).fill(200) } },
    { name: "NLP", path: "/api/v1/nlp", method: "POST",
      body: { note: "58-year-old female with stage II breast cancer. ER-positive, HER2-negative. CEA 2.3." } },
    { name: "Cost-Effectiveness", path: "/api/v1/cost-effectiveness", method: "POST",
      body: { twin_cost: 45000, twin_qaly: 4.2, standard_cost: 38000, standard_qaly: 3.8,
              population: 10000, per_patient_standard: 3800, per_patient_twin: 4500,
              adoption_rates: [0.1, 0.25, 0.4, 0.55, 0.7] } },
    { name: "Causal Inference", path: "/api/v1/causal", method: "POST",
      body: { n_samples: 200, treatment_effect: 0.3 } },
    { name: "Health Equity", path: "/api/v1/health-equity", method: "POST",
      body: { metric_name: "survival_rate", values_by_group: { white: [0.85, 0.82], black: [0.78, 0.75] } } },
    { name: "Audit", path: "/api/v1/audit", method: "POST",
      body: { actor: "demo", action: "api_test", resource_type: "patient", resource_id: "TWIN-001",
              framework: "HIPAA", evidence: { access_controls: true, encryption: true } } },
  ];

  c.innerHTML = `
    <div class="section-title">API Explorer</div>
    <p style="color:var(--muted);font-size:13px;margin-bottom:16px">
      Test any of the 36 module endpoints. Base URL: <strong>${esc(API_BASE)}</strong>
    </p>
    <div class="card api-form">
      <h3>Endpoint</h3>
      <select id="api-endpoint">
        ${endpoints.map((ep, i) => `<option value="${i}">${esc(ep.name)} — ${ep.method} ${ep.path}</option>`).join("")}
      </select>
      <h3 style="margin-top:12px">Request Body</h3>
      <textarea id="api-body"></textarea>
      <button onclick="runApiExplorer()">Send Request</button>
    </div>
    <div class="card">
      <h3>Response</h3>
      <div class="api-response" id="api-result">Select an endpoint and click Send Request</div>
    </div>
  `;

  // Set initial body
  const sel = document.getElementById("api-endpoint");
  const bodyEl = document.getElementById("api-body");
  function updateBody() {
    const ep = endpoints[sel.value];
    bodyEl.value = ep.body ? JSON.stringify(ep.body, null, 2) : "(no body — GET request)";
    bodyEl.disabled = !ep.body;
  }
  sel.addEventListener("change", updateBody);
  updateBody();

  // Store endpoints for use by runApiExplorer
  window._apiEndpoints = endpoints;
}

async function runApiExplorer() {
  const eps = window._apiEndpoints;
  const idx = document.getElementById("api-endpoint").value;
  const ep = eps[idx];
  const resultEl = document.getElementById("api-result");
  resultEl.textContent = "Loading…";
  try {
    const opts = { headers: { "Content-Type": "application/json" } };
    if (ep.body) {
      opts.method = "POST";
      const bodyText = document.getElementById("api-body").value;
      opts.body = bodyText;
    }
    const rsp = await fetch(`${API_BASE}${ep.path}`, opts);
    const json = await rsp.json();
    resultEl.textContent = JSON.stringify(json, null, 2);
  } catch (e) {
    resultEl.textContent = `Error: ${e.message}`;
  }
}
