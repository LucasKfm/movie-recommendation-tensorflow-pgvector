const $ = (id) => document.getElementById(id);
const api = (url, opts) => fetch(url, opts).then(async (r) => {
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
});
let currentUser = null, searchTimer = null;

const hue = (s) => [...s].reduce((h, c) => (h * 31 + c.charCodeAt(0)) % 360, 7);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const art = (m) => `linear-gradient(135deg, hsl(${hue(m.genres[0] || m.title)} 55% 38%), hsl(${hue(m.title)} 60% 22%))`;
function toast(msg) {
  const t = Object.assign(document.createElement("div"), { className: "toast", textContent: msg });
  document.body.append(t); setTimeout(() => t.remove(), 2600);
}

// ------------------------------------------------------------ status / treino
async function loadStatus() {
  const s = await api("/api/status");
  const pill = (ok, text) => `<span class="pill ${ok ? "ok" : "bad"}">${ok ? "●" : "○"} ${text}</span>`;
  $("status").innerHTML = pill(s.db, "Postgres") +
    pill(s.movies > 0, `${s.movies.toLocaleString()} filmes`) + pill(s.users > 0, `${s.users.toLocaleString()} usuários`) +
    pill(s.vectors, "vetores no pgvector") + pill(s.model, "modelo TensorFlow");
  if (s.metrics) showMetrics(s.metrics);
  return s;
}
function showMetrics(m) {
  const pct = (v) => (v * 100).toFixed(1) + "%";
  const best = Math.max(m.model_hit_rate, m.retrieval_hit_rate, m.popularity_hit_rate);
  const box = (label, v, sub) => `<div class="metric ${v === best ? "best" : ""}"><small>${label}</small><b>${pct(v)}</b><small>${sub}</small></div>`;
  $("metrics").innerHTML =
    box("Hit-rate@10 · rede neural", m.model_hit_rate, "pgvector + predict()") +
    box("Hit-rate@10 · só pgvector", m.retrieval_hit_rate, "similaridade cosseno") +
    box("Hit-rate@10 · mais populares", m.popularity_hit_rate, "baseline") +
    `<div class="metric"><small>Avaliado em</small><b>${m.users_evaluated}</b><small>usuários · ${m.train_seconds}s de treino</small></div>`;
}
function drawChart(epochs) {
  const line = (key, color) => {
    const vals = epochs.map((e) => e[key]);
    const max = Math.max(...epochs.flatMap((e) => [e.loss, e.val_loss])), min = 0;
    const pts = vals.map((v, i) => `${(i / Math.max(vals.length - 1, 1)) * 296 + 2},${106 - ((v - min) / (max - min || 1)) * 100}`);
    return `<polyline points="${pts.join(" ")}" stroke="${color}"/>`;
  };
  $("chart").innerHTML = line("loss", "#f5b942") + line("val_loss", "#58a6ff");
}
async function pollTraining() {
  const s = await api("/api/train/status");
  const lines = s.log.map((e) => e.type === "epoch"
    ? `época ${e.epoch}/${e.epochs}  loss=${e.loss.toFixed(3)}  val_loss=${e.val_loss.toFixed(3)}  val_auc=${e.val_auc.toFixed(3)}`
    : e.type === "stage" ? e.message : "✔ treino concluído");
  $("train-log").textContent = lines.join("\n"); $("train-log").scrollTop = 1e9;
  const epochs = s.log.filter((e) => e.type === "epoch");
  if (epochs.length) drawChart(epochs);
  if (s.running) return setTimeout(pollTraining, 700);
  $("btn-train").disabled = false; $("btn-train").textContent = "Treinar modelo";
  if (s.error) return toast("Erro no treino: " + s.error);
  if (s.metrics) { showMetrics(s.metrics); toast("Modelo treinado e vetores gravados no pgvector"); }
  await loadStatus();
  if (currentUser) selectUser(currentUser, true);
}
$("btn-train").onclick = async () => {
  try { await api("/api/train", { method: "POST" }); } catch (e) { return toast(e.message); }
  $("train-panel").hidden = false; $("btn-train").disabled = true; $("btn-train").textContent = "Treinando…";
  pollTraining();
};
$("btn-close-train").onclick = () => ($("train-panel").hidden = true);

// ------------------------------------------------------------------ usuários
async function loadUsers(q = "") {
  const users = await api("/api/users?q=" + encodeURIComponent(q));
  $("user-list").innerHTML = users.map((u) =>
    `<li data-id="${u.id}" class="${u.id === currentUser ? "active" : ""}"><span>${esc(u.name)}</span><small>${u.age} anos · ${u.watched} 🎞</small></li>`).join("");
}
$("user-list").onclick = (e) => { const li = e.target.closest("li"); if (li) selectUser(+li.dataset.id); };
$("user-search").oninput = (e) => { clearTimeout(searchTimer); searchTimer = setTimeout(() => loadUsers(e.target.value), 200); };

function card(m, { reco = false } = {}) {
  const score = m.score == null ? "" : `
    <div class="score"><span>${(m.score * 100).toFixed(0)}%</span><div class="bar"><i style="width:${m.score * 100}%"></i></div>
    <span class="muted" title="similaridade cosseno (pgvector)">cos ${m.similarity.toFixed(2)}</span></div>`;
  const people = [...(m.directors || []).slice(0, 1), ...(m.stars || []).slice(0, 2)].join(" · ");
  return `<div class="card">
    <div class="art" style="background:${art(m)}"><span>${m.year ?? ""}</span><span class="rating">★ ${m.rating?.toFixed(1)}</span></div>
    <div class="body">
      <h4>${esc(m.title)}</h4>
      <div class="sub">${esc(m.genres.slice(0, 3).join(" · "))}${m.duration_min ? " · " + m.duration_min + " min" : ""}</div>
      ${reco ? `<div class="desc">${esc(m.description || people)}</div>${score}` : `<div class="sub">${esc(people)}</div>`}
      <div class="actions">
        ${m.hit ? `<span class="hit" title="Este filme estava no histórico do usuário, mas foi escondido do treino">✓ acerto (histórico oculto)</span>` : "<span></span>"}
        ${reco ? `<button data-watch="${m.id}">Assistir</button>` : `<button data-unwatch="${m.id}" title="Remover do histórico">✕</button>`}
      </div>
    </div></div>`;
}

async function selectUser(id, keepScroll = false) {
  currentUser = id;
  [...$("user-list").children].forEach((li) => li.classList.toggle("active", +li.dataset.id === id));
  const u = await api("/api/users/" + id);
  $("empty").hidden = true; $("user-view").hidden = false;
  $("u-name").textContent = u.name;
  $("u-meta").textContent = `${u.age} anos · usuário #${u.id}`;
  $("avatar").textContent = u.name.split(" ").map((p) => p[0]).slice(0, 2).join("");
  $("avatar").style.background = `hsl(${hue(u.name)} 50% 40%)`;
  $("u-tastes").innerHTML = u.tastes.map((t) => `<span class="chip" title="gosto usado para gerar o histórico sintético">${esc(t)}</span>`).join("");
  $("h-count").textContent = `(${u.history.length} filmes)`;
  $("history").innerHTML = u.history.map((m) => card(m)).join("") || `<div class="muted">Sem histórico ainda (cold start).</div>`;
  await loadRecos();
}
async function loadRecos() {
  $("recos").innerHTML = ""; $("timings").innerHTML = ""; $("reco-note").hidden = true;
  try {
    const r = await api(`/api/users/${currentUser}/recommendations?k=12`);
    $("recos").innerHTML = r.recommendations.map((m) => card(m, { reco: true })).join("");
    const t = r.ms;
    $("timings").innerHTML = r.strategy === "cold_start" ? `<span class="pill">${t.total} ms</span>` :
      `<span class="pill">pgvector ${t.pgvector} ms · ${r.candidates} candidatos</span><span class="pill">predict() ${t.predict} ms</span>`;
    if (r.strategy === "cold_start") {
      $("reco-note").hidden = false;
      $("reco-note").textContent = "Usuário sem histórico: não há vetor de gosto, então mostramos os filmes mais populares. Registre alguns filmes assistidos para personalizar.";
    }
  } catch (e) {
    $("reco-note").hidden = false; $("reco-note").textContent = e.message + " — clique em “Treinar modelo”.";
  }
}
document.addEventListener("click", async (e) => {
  const w = e.target.closest("[data-watch]"), x = e.target.closest("[data-unwatch]");
  if (w) { await api(`/api/users/${currentUser}/watch`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ movie_id: w.dataset.watch }) }); toast("Vetor do usuário atualizado no pgvector"); }
  else if (x) { await api(`/api/users/${currentUser}/watch/${x.dataset.unwatch}`, { method: "DELETE" }); }
  else return;
  selectUser(currentUser, true); loadUsers($("user-search").value);
});

// busca de filme para registrar como assistido
let mTimer;
$("movie-search").oninput = (e) => {
  clearTimeout(mTimer);
  const q = e.target.value.trim();
  if (q.length < 2) return ($("movie-results").innerHTML = "");
  mTimer = setTimeout(async () => {
    const ms = await api("/api/movies/search?q=" + encodeURIComponent(q));
    $("movie-results").innerHTML = ms.map((m) => `<li data-watch="${m.id}">${esc(m.title)} <span class="muted">(${m.year})</span></li>`).join("");
  }, 200);
};
document.addEventListener("click", (e) => { if (!e.target.closest(".watch-box")) $("movie-results").innerHTML = ""; });

(async () => {
  const s = await loadStatus();
  if (s.movies) await loadUsers();
  if (!s.model) { $("train-panel").hidden = false; $("train-log").textContent = "Modelo ainda não treinado. Clique em “Treinar modelo”."; }
})();
