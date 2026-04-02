/* ═══════════════════════════════════════════════════════════
   SurvivorshipTwin Chrome Extension — Popup Logic
   ═══════════════════════════════════════════════════════════ */

let API_BASE = "http://localhost:8000";
let twinData = null;
let currentTab = "overview";

// ── Init ──
document.addEventListener("DOMContentLoaded", async () => {
  // Load saved API URL
  const stored = await chrome.storage.local.get(["api_url"]);
  if (stored.api_url) API_BASE = stored.api_url;

  document.getElementById("btn-load").addEventListener("click", loadTwin);
  document.getElementById("pid").addEventListener("keydown", e => {
    if (e.key === "Enter") loadTwin();
  });

  document.querySelectorAll(".tab").forEach(t => {
    t.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach(x => x.classList.remove("active"));
      t.classList.add("active");
      currentTab = t.dataset.tab;
      render();
    });
  });

  document.getElementById("open-webapp").addEventListener("click", e => {
    e.preventDefault();
    chrome.tabs.create({ url: `${API_BASE}/app/` });
  });
});

// ── API ──
async function apiCall(path) {
  const rsp = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" }
  });
  if (!rsp.ok) throw new Error(`${rsp.status}`);
  return rsp.json();
}

async function loadTwin() {
  const pid = document.getElementById("pid").value.trim() || "TWIN-001";
  const content = document.getElementById("content");
  const status = document.getElementById("status");
  content.innerHTML = '<div class="loading">Loading…</div>';
  status.className = "status";

  try {
    const rsp = await apiCall(`/api/v1/twin/${encodeURIComponent(pid)}`);
    twinData = rsp.data;
    status.className = "status";
    render();
  } catch (e) {
    status.className = "status err";
    content.innerHTML = `<div class="error-box">
      <strong>Connection failed</strong><br>
      ${esc(e.message)}<br><br>
      Start the API: <code>survivorship-twin api</code>
    </div>`;
  }
}

// ── Render ──
function render() {
  if (!twinData) return;
  const c = document.getElementById("content");
  const renderers = {
    overview: renderOverview,
    clinical: renderClinical,
    patient: renderPatient,
    equity: renderEquity,
    ml: renderML,
    outcomes: renderOutcomes,
    wearables: renderWearables,
  };
  (renderers[currentTab] || renderOverview)(c, twinData);
}

// ── Helpers ──
function esc(s) { const d = document.createElement("div"); d.textContent = s; return d.innerHTML; }
function fmt(v, dec = 1) { return v != null ? (typeof v === "number" ? v.toFixed(dec) : String(v)) : "—"; }
function pct(v) { return v != null ? (v * 100).toFixed(1) + "%" : "—"; }

function metricHtml(label, value, sub) {
  return `<div class="metric"><div class="label">${esc(label)}</div><div class="value">${esc(String(value))}</div>${sub ? `<div class="sub">${esc(sub)}</div>` : ""}</div>`;
}

function kvHtml(obj) {
  return Object.entries(obj)
    .map(([k, v]) => `<div class="kv"><span class="k">${esc(k)}</span><span class="v">${esc(String(v))}</span></div>`)
    .join("");
}

function badgeHtml(text, color) {
  return `<span class="badge badge-${color}">${esc(text)}</span>`;
}

// ═══════════════════════════════════════════════════════════
//  PAGE RENDERERS
// ═══════════════════════════════════════════════════════════

function renderOverview(c, d) {
  const arc = d.recovery_arc || {};
  const qol = d.qol || {};
  const ae = d.adverse_events || {};
  c.innerHTML = `
    <div class="row">
      ${metricHtml("Recovery", fmt(arc.current_score, 0), "/100")}
      ${metricHtml("Risk", arc.risk_tier || "—", "")}
    </div>
    <div class="row">
      ${metricHtml("QoL", fmt((qol.physical || 50) * 0.8 + (qol.emotional || 50) * 0.2, 0), "/100")}
      ${metricHtml("Toxicity", fmt(ae.burden, 1), ae.n_events ? ae.n_events + " events" : "")}
    </div>
    <div class="section-head">Adverse Events</div>
    ${ae.graded_events && ae.graded_events.length
      ? ae.graded_events.map(e =>
          `<div class="kv"><span class="k">${esc(e.term || "—")}</span><span class="v">${badgeHtml("G" + (e.grade || 0), e.grade >= 3 ? "red" : e.grade >= 2 ? "amber" : "green")}</span></div>`
        ).join("")
      : '<div style="color:var(--muted);font-size:12px">No events</div>'}
  `;
}

function renderClinical(c, d) {
  const gen = d.genomics || {};
  const pgx = d.pharmacogenomics || {};
  const bio = d.biomarkers || {};
  const com = d.comorbidity || {};
  c.innerHTML = `
    <div class="section-head">Genomics</div>
    <div class="row">
      ${metricHtml("PRS", fmt(gen.prs, 3), "")}
      ${metricHtml("TMB", fmt(gen.tmb, 1), "mut/Mb")}
    </div>
    <div class="section-head">Pharmacogenomics</div>
    ${kvHtml({ Gene: pgx.gene || "—", Phenotype: pgx.phenotype || "—", Activity: fmt(pgx.activity_score, 2) })}
    <div class="section-head">Biomarkers</div>
    ${kvHtml({ NLR: fmt(bio.nlr, 2), SII: fmt(bio.sii, 1), Alert: bio.alert || "—" })}
    <div class="section-head">Comorbidity</div>
    <div class="row">
      ${metricHtml("Charlson", fmt(com.charlson, 0), "")}
      ${metricHtml("Frailty", fmt(com.frailty, 2), "")}
    </div>
  `;
}

function renderPatient(c, d) {
  const sym = d.symptoms || {};
  const mh = d.mental_health || {};
  const nut = d.nutrition || {};
  const pa = d.physical_activity || {};
  const pal = d.palliative || {};
  c.innerHTML = `
    <div class="section-head">Symptoms</div>
    ${kvHtml(sym.scores || (typeof sym.burden === "object" ? sym.burden : { Burden: fmt(sym.burden, 1) }))}
    <div class="section-head">Mental Health</div>
    <div class="row">
      ${metricHtml("Distress", fmt(mh.distress_score || mh.distress, 0), "/10")}
      ${metricHtml("PHQ-9", fmt(mh.phq9_total || mh.phq9, 0), "")}
    </div>
    <div class="row">
      ${metricHtml("GAD-7", fmt(mh.gad7_total || mh.gad7, 0), "")}
      ${metricHtml("Resilience", fmt(mh.resilience, 1), "")}
    </div>
    <div class="section-head">Nutrition</div>
    ${kvHtml({ "PG-SGA": fmt(nut.pgsga, 0), Calories: fmt(nut.calories, 0), Protein: fmt(nut.protein, 0) })}
    <div class="section-head">Activity & Palliative</div>
    <div class="row">
      ${metricHtml("Weekly Min", fmt(pa.total_minutes, 0), "")}
      ${metricHtml("PPS", fmt(pal.pps, 0), "/100")}
    </div>
  `;
}

function renderEquity(c, d) {
  const sdoh = d.social_determinants || {};
  const fin = d.financial_toxicity || {};
  const eq = d.health_equity || {};
  const read = d.readability || {};
  c.innerHTML = `
    <div class="section-head">Social Determinants</div>
    ${kvHtml(sdoh.needs || sdoh.screening || sdoh)}
    <div class="section-head">Financial Toxicity</div>
    ${metricHtml("COST Score", fmt(fin.cost_score || fin.score, 0), fin.risk_level || "")}
    <div class="section-head">Equity & Fairness</div>
    ${eq.fairness ? kvHtml(typeof eq.fairness === "object" ? eq.fairness : { score: eq.fairness }) : '<div style="color:var(--muted);font-size:12px">—</div>'}
    <div class="section-head">Readability</div>
    ${read ? kvHtml(typeof read === "object" ? read : { score: read }) : "—"}
  `;
}

function renderML(c, d) {
  const causal = d.causal || {};
  const temporal = d.temporal || {};
  const rl = d.reinforcement || {};
  const unc = d.uncertainty || {};
  const kg = d.knowledge_graph || {};
  c.innerHTML = `
    <div class="section-head">Causal Inference</div>
    ${metricHtml("ATE", fmt(causal.ate_estimate || (causal.ate && causal.ate.estimate), 3), "")}
    <div class="section-head">Temporal</div>
    ${kvHtml({ "Change Points": Array.isArray(temporal.changepoints) ? temporal.changepoints.join(", ") : "—", "RL Reward": fmt(rl.reward, 2) })}
    <div class="section-head">Uncertainty</div>
    ${unc.calibration ? kvHtml(typeof unc.calibration === "object" ? unc.calibration : { ECE: unc.calibration }) : "—"}
    <div class="section-head">Knowledge Graph</div>
    ${kvHtml({ Nodes: kg.nodes || "—", Path: Array.isArray(kg.path) ? kg.path.join(" → ") : "—" })}
  `;
}

function renderOutcomes(c, d) {
  const ce = d.cost_effectiveness || {};
  const surv = d.survival || {};
  const nlp = d.nlp || {};
  c.innerHTML = `
    <div class="section-head">Cost-Effectiveness</div>
    <div class="row">
      ${metricHtml("QALY", fmt(ce.qaly, 2), "")}
      ${metricHtml("ICER", ce.icer ? "$" + fmt(ce.icer, 0) : "—", "/QALY")}
    </div>
    <div class="section-head">Survival</div>
    ${kvHtml({ "RMST": fmt(surv.rmst, 1) + " mo", "Cure Fraction": pct(surv.cure_fraction) })}
    <div class="section-head">NLP Entities</div>
    ${nlp.entities && nlp.entities.length
      ? nlp.entities.slice(0, 8).map(e =>
          `<div class="kv"><span class="k">${esc(e.text || "—")}</span><span class="v">${badgeHtml(e.label || "—", e.negated ? "red" : "blue")}</span></div>`
        ).join("")
      : '<div style="color:var(--muted);font-size:12px">—</div>'}
  `;
}

function renderWearables(c, d) {
  const w = d.wearables || {};
  const vitals = w.vitals || {};
  const hrv = w.hrv || {};
  const af = w.af_risk || {};
  const cardio = w.cardiotoxicity || {};
  const act = w.activity || {};
  const slp = w.sleep || {};
  c.innerHTML = `
    <div class="section-head">Vitals & Cardiac</div>
    <div class="row">
      ${metricHtml("HR", fmt(vitals.mean || vitals.hr_mean, 0), "bpm")}
      ${metricHtml("HRV", fmt(hrv.sdnn, 1), "ms SDNN")}
    </div>
    <div class="row">
      ${metricHtml("AF Risk", pct(af.risk || af.probability), af.category || "")}
      ${metricHtml("CardioTox", cardio.alert ? badgeHtml("ALERT", "red") : badgeHtml("OK", "green"), "")}
    </div>
    <div class="section-head">Activity & Sleep</div>
    ${kvHtml({
      "Steps": fmt(act.total_steps, 0),
      "Active Min": fmt(act.active_minutes, 0),
      "Sleep Eff": pct(slp.efficiency),
      "Sleep Hrs": fmt(slp.total_hours || (slp.total_minutes && slp.total_minutes / 60), 1)
    })}
  `;
}
