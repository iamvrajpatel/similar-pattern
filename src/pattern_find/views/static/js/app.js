const api = {
  async get(path) {
    const response = await fetch(path);
    return handleResponse(response);
  },
  async post(path, body) {
    const response = await fetch(path, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body)
    });
    return handleResponse(response);
  }
};

async function handleResponse(response) {
  const text = await response.text();
  let payload = {};
  if (text) {
    payload = JSON.parse(text);
  }
  if (!response.ok) {
    const detail = payload.detail || payload.error || response.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return payload;
}

function errorMessage(error) {
  if (!error) return "Something went wrong.";
  if (typeof error.message === "string") return error.message;
  return String(error);
}

function showToast(type, title, message) {
  const container = byId("toastContainer");
  if (!container || !window.bootstrap) return;
  const id = `toast-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  const tone = type === "error" ? "danger" : type === "success" ? "success" : "primary";
  const toast = document.createElement("div");
  toast.id = id;
  toast.className = `toast toast-${type}`;
  toast.setAttribute("role", "alert");
  toast.setAttribute("aria-live", "assertive");
  toast.setAttribute("aria-atomic", "true");
  toast.innerHTML = `
    <div class="toast-header">
      <span class="badge text-bg-${tone} me-2">&nbsp;</span>
      <strong class="me-auto">${title}</strong>
      <button type="button" class="btn-close" data-bs-dismiss="toast" aria-label="Close"></button>
    </div>
    <div class="toast-body">${message}</div>`;
  container.appendChild(toast);
  const instance = new bootstrap.Toast(toast, {delay: type === "error" ? 8000 : 3500});
  toast.addEventListener("hidden.bs.toast", () => toast.remove());
  instance.show();
}

function setLoading(active, message = "Working...") {
  const loader = byId("globalLoader");
  const text = byId("loaderText");
  if (!loader) return;
  if (text) text.textContent = message;
  loader.classList.toggle("d-none", !active);
}

async function withLoader(message, action, successTitle = null) {
  setLoading(true, message);
  try {
    const result = await action();
    if (successTitle) {
      showToast("success", successTitle, "Completed successfully.");
    }
    return result;
  } catch (error) {
    const messageText = errorMessage(error);
    showToast("error", "Action failed", messageText);
    writeJson("output", {error: messageText});
    return null;
  } finally {
    setLoading(false);
  }
}

function byId(id) {
  return document.getElementById(id);
}

function writeJson(id, payload) {
  const node = byId(id);
  if (node) {
    node.textContent = JSON.stringify(payload, null, 2);
  }
}

function normalizeSearchPayload(search) {
  if (!search) return null;
  return {
    search_id: search.search_id ?? search.id,
    query_window_id: search.query_window_id,
    parameters: search.parameters || null,
    results: search.results || []
  };
}

function rememberSearch(search) {
  const normalized = normalizeSearchPayload(search);
  if (!normalized?.search_id) return;
  window.lastSearch = normalized;
  localStorage.setItem("patternFind.lastSearchId", String(normalized.search_id));
}

async function resolveLastSearch() {
  if (window.lastSearch?.results?.length) {
    return window.lastSearch;
  }
  const storedId = localStorage.getItem("patternFind.lastSearchId");
  if (storedId) {
    try {
      const saved = await api.get(`/api/search/${storedId}`);
      const normalized = normalizeSearchPayload(saved);
      window.lastSearch = normalized;
      return normalized;
    } catch (error) {
      localStorage.removeItem("patternFind.lastSearchId");
    }
  }
  const latest = await api.get("/api/search/latest");
  const normalized = normalizeSearchPayload(latest);
  rememberSearch(normalized);
  return normalized;
}

async function loadSelectors() {
  const [symbols, timeframes, models] = await Promise.all([
    api.get("/api/symbols"),
    api.get("/api/timeframes"),
    api.get("/api/models")
  ]);
  fillSelect("symbol", symbols.symbols.map((item) => item.name));
  fillSelect("timeframe", timeframes.timeframes.map((item) => item.name));
  fillSelect("embedding_model", models.models.map((item) => item.name));
}

function fillSelect(id, values) {
  const select = byId(id);
  if (!select || select.options.length > 0) return;
  values.forEach((value) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  });
}

async function refreshStats(showSuccess = false) {
  try {
    const stats = await api.get("/api/statistics");
    Object.entries(stats).forEach(([key, value]) => {
      const node = byId(`stat-${key}`);
      if (node) node.textContent = value;
    });
    writeJson("output", stats);
    if (showSuccess) showToast("success", "Statistics refreshed", "Metadata counts are up to date.");
  } catch (error) {
    const message = errorMessage(error);
    showToast("error", "Statistics failed", message);
    writeJson("output", {error: message});
  }
}

async function downloadCandles() {
  return withLoader("Downloading Binance candles...", async () => {
    const body = formBody();
    body.start = byId("start")?.value || null;
    body.end = byId("end")?.value || null;
    body.incremental = byId("incremental")?.checked || false;
    const result = await api.post("/api/download", body);
    writeJson("output", result);
    await refreshStats();
    showToast("success", "Download complete", `${result.candles ?? 0} candles processed.`);
  });
}

async function generateWindows() {
  return withLoader("Generating rolling windows...", async () => {
    const body = formBody();
    body.window_size = Number(byId("window_size").value);
    body.future_horizon = Number(byId("future_horizon").value);
    const result = await api.post("/api/history", body);
    writeJson("output", result);
    await refreshStats();
    showToast("success", "Windows generated", `${result.windows ?? 0} windows processed.`);
  });
}

async function embedWindows() {
  return withLoader("Generating embeddings...", async () => {
    const body = {
      symbol: byId("symbol")?.value || null,
      timeframe: byId("timeframe")?.value || null,
      model: byId("embedding_model")?.value || null,
      metric: byId("distance_metric")?.value || "cosine",
      batch_size: Number(byId("batch_size")?.value || 256)
    };
    const result = await api.post("/api/embed", body);
    writeJson("output", result);
    await refreshStats();
    showToast("success", "Embeddings generated", `${result.embedded ?? 0} vectors stored.`);
  });
}

async function runSearch() {
  return withLoader("Searching similar patterns...", async () => {
    const body = formBody();
    body.window_size = Number(byId("window_size").value);
    body.future_horizon = Number(byId("future_horizon").value);
    body.embedding_model = byId("embedding_model")?.value || null;
    body.distance_metric = byId("distance_metric")?.value || "cosine";
    body.top_k = Number(byId("top_k")?.value || 25);
    body.min_similarity = byId("min_similarity")?.value ? Number(byId("min_similarity").value) : null;
    body.regime_filter = regimeFilter();
    const search = await api.post("/api/search", body);
    writeJson("output", search);
    rememberSearch(search);
    showToast(
      "success",
      "Search complete",
      `${search.results?.length ?? 0} matches retrieved, ${search.images?.length ?? 0} images exported.`
    );
  });
}

async function runForecast() {
  return withLoader("Running current-window forecast...", async () => {
    const body = formBody();
    body.window_size = Number(byId("window_size").value);
    body.future_horizon = Number(byId("future_horizon").value);
    body.embedding_model = byId("embedding_model")?.value || null;
    body.distance_metric = byId("distance_metric")?.value || "cosine";
    body.top_k = Number(byId("top_k")?.value || 25);
    body.min_similarity = byId("min_similarity")?.value ? Number(byId("min_similarity").value) : null;
    body.regime_filter = regimeFilter();
    const forecast = await api.post("/api/forecast", body);
    writeJson("output", forecast);
    renderForecast(forecast);
    rememberSearch({
      search_id: forecast.search_id,
      query_window_id: null,
      results: forecast.matches || [],
      parameters: {
        mode: "current_forecast",
        symbol: forecast.symbol,
        timeframe: forecast.timeframe,
        future_horizon: forecast.future_horizon
      }
    });
    showToast(
      "success",
      "Forecast complete",
      `${forecast.matches?.length ?? 0} matches analyzed, ${forecast.images?.length ?? 0} images exported.`
    );
  });
}

async function analyzeLastSearch() {
  return withLoader("Analyzing retrieved outcomes...", async () => {
    const search = await resolveLastSearch();
    if (!search?.results?.length) {
      throw new Error("Run a search first.");
    }
    const analysis = await api.post("/api/analyze", {
      matches: search.results,
      search_result_id: search.search_id,
      monte_carlo: byId("monte_carlo")?.checked || false
    });
    writeJson("output", analysis);
    renderAnalysis(analysis);
    showToast("success", "Analysis complete", "Probability statistics are ready.");
  });
}

function renderForecast(payload) {
  const forecast = payload.forecast || {};
  const values = {
    direction_bias: forecast.direction_bias || "n/a",
    probability_up: formatNumber(forecast.probability_up),
    probability_down: formatNumber(forecast.probability_down),
    expected_return_pct: formatNumber(forecast.expected_return_pct),
    expected_move_points: formatNumber(forecast.expected_move_points, 2),
    expected_risk_reward: formatNumber(forecast.expected_risk_reward, 2),
    expected_upside_points: formatNumber(forecast.expected_upside_points, 2),
    expected_downside_points: formatNumber(forecast.expected_downside_points, 2)
  };
  Object.entries(values).forEach(([key, value]) => {
    const node = byId(`forecast-${key}`);
    if (node) node.textContent = value;
  });
}

function formBody() {
  return {
    symbol: byId("symbol").value,
    timeframe: byId("timeframe").value
  };
}

function regimeFilter() {
  const keys = ["trend", "volatility", "volume", "trend_strength"];
  const filter = {};
  keys.forEach((key) => {
    const node = byId(`regime_${key}`);
    if (node && node.value) filter[key] = node.value;
  });
  return Object.keys(filter).length ? filter : null;
}

function renderAnalysis(analysis) {
  const stats = analysis.statistics || {};
  ["probability_up", "probability_down", "expected_return", "win_rate"].forEach((key) => {
    const node = byId(`analysis-${key}`);
    if (node) node.textContent = Number(stats[key] || 0).toFixed(4);
  });
  const canvas = byId("returnsChart");
  if (!canvas || !analysis.histograms?.returns) return;
  const hist = analysis.histograms.returns;
  new Chart(canvas, {
    type: "bar",
    data: {
      labels: hist.bins.slice(0, -1).map((value) => value.toFixed(4)),
      datasets: [{label: "Future return distribution", data: hist.counts, backgroundColor: "#0f766e"}]
    }
  });
}

const galleryImageOrder = {
  current_window: 0,
  historical_matching_window: 1,
  overlay_comparison: 2,
  future_movement: 3,
  full_context: 4
};

function imageLabel(type) {
  return String(type || "image").replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function formatNumber(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "n/a";
  return Number(value).toFixed(digits);
}

function groupGalleryImages(images) {
  const groups = new Map();
  images.forEach((image) => {
    const metadata = image.metadata || {};
    const searchId = metadata.search_id || "unknown";
    const patternNumber = metadata.pattern_number || "unknown";
    const windowId = metadata.window_id || metadata.historical_window_id || "unknown";
    const groupId = `search-${searchId}-pattern-${patternNumber}-window-${windowId}`;
    if (!groups.has(groupId)) {
      groups.set(groupId, {
        group_id: groupId,
        search_id: searchId === "unknown" ? null : searchId,
        pattern_number: patternNumber === "unknown" ? null : patternNumber,
        window_id: windowId === "unknown" ? null : windowId,
        historical_date: metadata.historical_date,
        current_date: metadata.current_date,
        similarity_score: metadata.similarity_score,
        future_return: metadata.future_return,
        regime: metadata.regime,
        images: []
      });
    }
    groups.get(groupId).images.push(image);
  });
  return Array.from(groups.values()).map((group) => ({
    ...group,
    images: group.images.sort((a, b) => (galleryImageOrder[a.type] ?? 99) - (galleryImageOrder[b.type] ?? 99))
  }));
}

function filteredGalleryGroups() {
  const groups = [...(window.galleryGroups || [])];
  const timeframeFilter = (byId("galleryTimeframeFilter")?.value || "").trim().toLowerCase();
  const regimeFilterValue = (byId("galleryRegimeFilter")?.value || "").trim().toLowerCase();
  const sortMode = byId("gallerySort")?.value || "similarity";
  const filtered = groups.filter((group) => {
    const imageText = group.images.map((image) => `${image.path} ${JSON.stringify(image.metadata || {})}`).join(" ").toLowerCase();
    const regimeText = JSON.stringify(group.regime || group.images[0]?.metadata?.regime || {}).toLowerCase();
    return (!timeframeFilter || imageText.includes(timeframeFilter)) && (!regimeFilterValue || regimeText.includes(regimeFilterValue));
  });
  filtered.sort((a, b) => {
    if (sortMode === "profit") return Number(b.future_return ?? -Infinity) - Number(a.future_return ?? -Infinity);
    if (sortMode === "loss") return Number(a.future_return ?? Infinity) - Number(b.future_return ?? Infinity);
    if (sortMode === "date") return String(b.historical_date || "").localeCompare(String(a.historical_date || ""));
    return Number(b.similarity_score ?? -Infinity) - Number(a.similarity_score ?? -Infinity);
  });
  return filtered;
}

function renderGalleryGroups() {
  const grid = byId("galleryGrid");
  if (!grid) return;
  const groups = filteredGalleryGroups();
  grid.innerHTML = "";
  if (!groups.length) {
    grid.innerHTML = `<div class="result-panel">No grouped pattern images found.</div>`;
    return;
  }
  groups.forEach((group) => {
    const section = document.createElement("article");
    section.className = "pattern-group";
    const imagesHtml = group.images.map((image) => `
      <div class="pattern-image-card">
        <a href="/${image.path}" target="_blank"><img src="/${image.path}" alt="${imageLabel(image.type)}"></a>
        <div class="pattern-image-label">${imageLabel(image.type)}</div>
      </div>`).join("");
    section.innerHTML = `
      <div class="pattern-group-header">
        <div>
          <h2 class="pattern-group-title">Pattern ${group.pattern_number ?? "n/a"} · Historical Match</h2>
          <div class="pattern-group-meta">
            <span class="meta-chip">Search ${group.search_id ?? "n/a"}</span>
            <span class="meta-chip">Window ${group.window_id ?? "n/a"}</span>
            <span class="meta-chip">Historical ${group.historical_date || "n/a"}</span>
            <span class="meta-chip">Current ${group.current_date || "n/a"}</span>
            <span class="meta-chip">Similarity ${formatNumber(group.similarity_score)}</span>
            <span class="meta-chip">Future return ${formatNumber(group.future_return)}</span>
          </div>
        </div>
      </div>
      <div class="pattern-image-grid">${imagesHtml}</div>`;
    grid.appendChild(section);
  });
}

async function loadGallery(showSuccess = true) {
  return withLoader("Loading pattern gallery...", async () => {
    const payload = await api.get("/api/gallery");
    window.galleryGroups = payload.groups?.length ? payload.groups : groupGalleryImages(payload.images || []);
    renderGalleryGroups();
    if (showSuccess) showToast("success", "Gallery loaded", `${window.galleryGroups.length} pattern groups available.`);
  });
}

async function loadSettings() {
  return withLoader("Loading settings...", async () => {
    const settings = await api.get("/api/settings");
    writeJson("output", settings);
    showToast("success", "Settings loaded", "Configuration is visible in the output panel.");
  });
}

async function runCleanup() {
  const body = {
    target: byId("cleanupTarget")?.value || "images",
    confirm: byId("cleanupConfirm")?.value || "",
    delete_files: byId("cleanupDeleteFiles")?.checked ?? true,
    delete_qdrant: byId("cleanupDeleteQdrant")?.checked ?? true
  };
  if (body.confirm !== "DELETE") {
    const error = {error: 'Type DELETE in the confirmation field before cleanup.'};
    writeJson("output", error);
    showToast("error", "Cleanup blocked", error.error);
    return null;
  }
  return withLoader("Running cleanup...", async () => {
    let result;
    try {
      result = await api.post("/api/settings/cleanup", body);
    } catch (error) {
      if (!String(errorMessage(error)).includes("Not Found")) {
        throw error;
      }
      result = await api.post("/api/cleanup", body);
    }
    writeJson("output", result);
    byId("cleanupConfirm").value = "";
    await refreshStats();
    const deleted = Object.entries(result.deleted || {})
      .map(([key, value]) => `${key}: ${value}`)
      .join(", ");
    showToast("success", "Cleanup complete", deleted || "No database rows matched the selected target.");
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  try {
    await loadSelectors();
    await refreshStats();
    await loadGallery(false);
    const storedId = localStorage.getItem("patternFind.lastSearchId");
    if (storedId) {
      window.lastSearch = {search_id: Number(storedId), results: []};
    }
  } catch (error) {
    writeJson("output", {error: errorMessage(error)});
  }
});
