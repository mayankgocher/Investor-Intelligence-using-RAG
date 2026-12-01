const state = { reports: [], selected: null, sessionId: null, polling: null };
const $ = (id) => document.getElementById(id);
const inr = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 });

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || res.statusText);
  return body;
}

async function loadReports() {
  state.reports = await api("/api/reports");
  const list = $("report-list");
  if (!state.reports.length) { list.innerHTML = '<li class="muted">No reports yet.</li>'; return; }
  list.innerHTML = state.reports.map((r) => `
    <li data-id="${r.id}" class="${state.selected === r.id ? "active" : ""}">
      <span>${esc(r.company_name)}<br><span class="muted">${esc(r.fiscal_year)}</span></span>
      <span class="pill ${esc(r.status)}">${esc(r.status)}</span>
    </li>`).join("");
  list.querySelectorAll("li[data-id]").forEach((li) => li.addEventListener("click", () => selectReport(Number(li.dataset.id))));
  const busy = state.reports.some((r) => r.status === "processing");
  if (busy && !state.polling) state.polling = setInterval(refresh, 4000);
  if (!busy && state.polling) { clearInterval(state.polling); state.polling = null; }
}

async function refresh() {
  await loadReports();
  if (state.selected) await selectReport(state.selected, true);
}

function kpiCard(k, filename) {
  let value = "—", unit = "", badge = '<span class="badge missing">Not found</span>';
  if (k.found && k.value_normalized !== null) {
    value = k.unit_normalized === "INR per share" ? `₹${inr.format(k.value_normalized)}` : `₹${inr.format(k.value_normalized)}`;
    unit = k.unit_normalized === "INR per share" ? "per share" : "crore";
  } else if (k.found) {
    value = esc(k.value_as_printed); unit = esc(k.unit_as_printed || "");
  }
  if (k.found) {
    badge = k.verified
      ? '<span class="badge ok">Verified</span>'
      : `<span class="badge review" title="${esc((k.flags || []).join(", "))}">Needs review</span>`;
  }
  const page = k.page_number ? `<a href="/pdfs/${encodeURIComponent(filename)}#page=${k.page_number}" target="_blank">p${k.page_number}</a>` : "";
  const details = k.found ? `
    <details><summary>Evidence</summary>
      <div>Printed: <b>${esc(k.value_as_printed)}</b> ${esc(k.unit_as_printed || "")} · column ${esc(k.year_column || "?")}</div>
      <div>${esc(k.basis || "")} · ${esc((k.entity || []).join(", "))}</div>
      <pre>${esc(k.evidence || "")}</pre>
      ${(k.flags || []).length ? `<div>Flags: ${esc(k.flags.join(", "))}</div>` : ""}
    </details>` : "";
  return `<div class="kpi">
      <div class="label">${esc(k.label)}</div>
      <div class="value">${value}</div><div class="unit">${unit}</div>
      <div class="meta">${badge}${page}</div>${details}
    </div>`;
}

async function selectReport(id, silent = false) {
  if (state.selected !== id) {
    state.sessionId = null;
    if (!silent) $("chat-log").innerHTML = '<p class="muted">Answers use only the report and cite its pages.</p>';
  }
  state.selected = id;
  const r = await api(`/api/reports/${id}`);
  document.querySelectorAll("#report-list li").forEach((li) => li.classList.toggle("active", Number(li.dataset.id) === id));
  const pdf = `/pdfs/${encodeURIComponent(r.filename)}`;
  $("report-header").innerHTML = `
    <h2>${esc(r.company_name)} · ${esc(r.fiscal_year)}</h2>
    <p class="muted">${r.status === "done" ? `${r.page_count} pages · ${r.chunk_count} chunks · ` : ""}
      <span class="pill ${esc(r.status)}">${esc(r.status)}</span> · <a href="${pdf}" target="_blank">Open PDF</a></p>
    ${r.error ? `<p class="msg" style="color:var(--bad)">${esc(r.error)}</p>` : ""}`;
  $("kpi-grid").innerHTML = (r.kpis || []).map((k) => kpiCard(k, r.filename)).join("") ||
    (r.status === "processing" ? '<p class="muted">Processing… parsing, indexing and extracting KPIs.</p>' : "");
  const ready = r.status === "done";
  ["question", "ask", "new-chat"].forEach((x) => ($(x).disabled = !ready));
}

function addBubble(html, cls) {
  const div = document.createElement("div");
  div.className = `bubble ${cls}`;
  div.innerHTML = html;
  $("chat-log").appendChild(div);
  $("chat-log").scrollTop = $("chat-log").scrollHeight;
  return div;
}

$("chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("question").value.trim();
  if (!q || !state.selected) return;
  const report = state.reports.find((r) => r.id === state.selected);
  if ($("chat-log").querySelector(".muted")) $("chat-log").innerHTML = "";
  addBubble(esc(q), "user");
  $("question").value = "";
  const pending = addBubble("Thinking…", "bot");
  try {
    const res = await api("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ report_id: state.selected, question: q, session_id: state.sessionId }),
    });
    state.sessionId = res.session_id;
    const sources = res.sources.map((s) => `<a class="source" target="_blank"
        href="/pdfs/${encodeURIComponent(report.filename)}#page=${s.page_number}">p${s.page_number} · ${esc(s.basis || s.section || "")}</a>`).join("");
    const rewritten = res.search_query !== q ? `<div class="rewritten">Searched as: ${esc(res.search_query)}</div>` : "";
    pending.innerHTML = `${esc(res.answer)}${rewritten}<div class="sources">${sources}</div>`;
  } catch (err) {
    pending.innerHTML = `<span style="color:var(--bad)">${esc(err.message)}</span>`;
  }
});

$("new-chat").addEventListener("click", async () => {
  if (state.sessionId) await api(`/api/chat/reset?session_id=${state.sessionId}`, { method: "POST" });
  state.sessionId = null;
  $("chat-log").innerHTML = '<p class="muted">New chat started.</p>';
});

$("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("file").files[0];
  if (!file) return;
  const data = new FormData();
  data.append("file", file);
  $("upload-msg").textContent = "Uploading…";
  try {
    const res = await api("/api/reports", { method: "POST", body: data });
    $("upload-msg").textContent = `Processing ${res.filename}. This takes a few minutes.`;
    await loadReports();
    await selectReport(res.id);
  } catch (err) {
    $("upload-msg").textContent = err.message;
  }
});

loadReports();
