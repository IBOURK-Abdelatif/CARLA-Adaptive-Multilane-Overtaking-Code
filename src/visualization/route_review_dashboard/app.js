const FILTERS = [
  "All",
  "Unreviewed",
  "Accepted",
  "Rejected",
  "EASY",
  "MEDIUM",
  "HARD",
  "Technical warnings",
  "Duplicate warning",
];

const SORTS = [
  { value: "route_id", label: "Route ID" },
  { value: "route_length_m", label: "Route length" },
  { value: "longest_overtaking_corridor_m", label: "Longest corridor" },
  { value: "overtaking_distance_percentage", label: "Corridor percentage" },
  { value: "junction_count", label: "Junction count" },
  { value: "traffic_light_count", label: "Traffic-light count" },
  { value: "curvature_smoothed_max", label: "Curvature" },
  { value: "topology_event_count", label: "Topology events" },
];

const LAYERS = [
  { key: "route", label: "Route" },
  { key: "corridors", label: "Corridors" },
  { key: "no_overtake", label: "No-overtake" },
  { key: "junction", label: "Junctions" },
  { key: "traffic_light", label: "Traffic lights" },
  { key: "curve", label: "Curves" },
  { key: "lane_ending", label: "Lane endings" },
  { key: "merge_split", label: "Merge/split" },
];

const MANUAL_DECISIONS = ["UNREVIEWED", "ACCEPT", "REJECT", "NEEDS_SECOND_REVIEW"];
const MANUAL_DIFFICULTIES = ["", "EASY", "MEDIUM", "HARD"];
const REVIEW_CONFIDENCE = ["", "HIGH", "MEDIUM", "LOW"];
const DUPLICATE_DECISIONS = [
  "UNSPECIFIED",
  "KEEP_BOTH",
  "PREFER_THIS_ROUTE",
  "DROP_IN_FINALIZATION",
];

const PRIMARY_CHALLENGES = [
  "Long route",
  "Short overtaking window",
  "Junctions",
  "Traffic lights",
  "Curvature",
  "Lane disappearance",
  "Lane reduction",
  "Merge",
  "Split",
  "Limited spawn placement",
  "Multiple no-overtake regions",
  "Other",
];

const state = {
  manifest: null,
  reviewBundle: null,
  currentRouteId: null,
  currentRouteData: null,
  filter: "All",
  sort: "route_id",
  search: "",
  layerVisibility: {
    route: true,
    corridors: true,
    no_overtake: true,
    junction: true,
    traffic_light: true,
    curve: true,
    lane_ending: true,
    merge_split: true,
  },
  svgRuntime: null,
};

document.addEventListener("DOMContentLoaded", () => {
  bootstrap().catch((error) => {
    console.error(error);
    document.getElementById("map-empty-state").textContent = `Failed to load dashboard: ${error.message}`;
  });
});

async function bootstrap() {
  state.manifest = await fetchJson("review_manifest.json");
  state.reviewBundle = loadStoredReviewBundle() || buildEmptyReviewBundle(state.manifest);
  normalizeReviewBundle(state.reviewBundle, state.manifest);
  initializeControls();
  renderAll();
}

function initializeControls() {
  const filterSelect = document.getElementById("route-filter");
  FILTERS.forEach((label) => addOption(filterSelect, label, label));
  filterSelect.value = state.filter;
  filterSelect.addEventListener("change", (event) => {
    state.filter = event.target.value;
    renderRouteList();
  });

  const sortSelect = document.getElementById("route-sort");
  SORTS.forEach((item) => addOption(sortSelect, item.value, item.label));
  sortSelect.value = state.sort;
  sortSelect.addEventListener("change", (event) => {
    state.sort = event.target.value;
    renderRouteList();
  });

  document.getElementById("route-search").addEventListener("input", (event) => {
    state.search = event.target.value.toLowerCase().trim();
    renderRouteList();
  });

  populateSelect("manual-decision", MANUAL_DECISIONS);
  populateSelect("manual-difficulty", MANUAL_DIFFICULTIES);
  populateSelect("manual-confidence", REVIEW_CONFIDENCE);
  populateSelect("manual-duplicate-decision", DUPLICATE_DECISIONS);
  buildChallengeCheckboxes();
  buildLayerToggles();

  document.getElementById("save-review-btn").addEventListener("click", saveCurrentReview);
  document.getElementById("copy-command-btn").addEventListener("click", copyCarlaCommand);
  document.getElementById("export-json-btn").addEventListener("click", exportJson);
  document.getElementById("export-csv-btn").addEventListener("click", exportCsv);
  document.getElementById("export-summary-btn").addEventListener("click", exportSummary);
  document.getElementById("import-json-input").addEventListener("change", importJson);
  document.getElementById("reset-reviews-btn").addEventListener("click", resetReviews);
  document.getElementById("reset-view-btn").addEventListener("click", resetSvgViewBox);
  document.getElementById("fullscreen-btn").addEventListener("click", openFullscreenMap);
}

function renderAll() {
  renderSummary();
  renderRouteList();
  if (!state.currentRouteId && state.manifest.routes.length > 0) {
    state.currentRouteId = state.manifest.routes[0].route_id;
  }
  selectRoute(state.currentRouteId);
}

function renderSummary() {
  const summary = summarize();
  const metrics = [
    ["Total routes", summary.totalRoutes],
    ["Reviewed", summary.reviewedRoutes],
    ["Accepted", summary.acceptedRoutes],
    ["Rejected", summary.rejectedRoutes],
    ["Easy", summary.easyCount],
    ["Medium", summary.mediumCount],
    ["Hard", summary.hardCount],
    ["Remaining", summary.remainingRoutes],
  ];
  const container = document.getElementById("summary-metrics");
  container.innerHTML = "";
  metrics.forEach(([label, value]) => {
    const card = document.createElement("div");
    card.className = "metric-box";
    card.innerHTML = `<div class="metric-label">${label}</div><div class="metric-value">${value}</div>`;
    container.appendChild(card);
  });
  const totalReviewable = Math.max(summary.autoValidCount, 1);
  const pct = Math.round((summary.reviewedAutoValidRoutes / totalReviewable) * 100);
  document.getElementById("progress-bar").style.width = `${pct}%`;
  document.getElementById("progress-label").textContent = `${summary.reviewedAutoValidRoutes}/${summary.autoValidCount} auto-valid reviewed`;
}

function renderRouteList() {
  const list = document.getElementById("route-list");
  const routes = filteredRoutes();
  document.getElementById("route-count-label").textContent = String(routes.length);
  list.innerHTML = "";
  routes.forEach((route) => {
    const review = latestReview(route.route_id);
    const manualStatus = review ? review.decision : "UNREVIEWED";
    const item = document.createElement("button");
    item.type = "button";
    item.className = `route-item${state.currentRouteId === route.route_id ? " active" : ""}`;
    item.addEventListener("click", () => selectRoute(route.route_id));
    item.innerHTML = `
      <div class="route-title">
        <span>${route.route_id}</span>
        <span class="pill ${route.automatic_status === "AUTO_VALID" ? "valid" : "invalid"}">${route.automatic_status}</span>
      </div>
      <div class="route-meta">
        <span class="pill ${manualStatusClass(manualStatus)}">${manualStatus}</span>
        <span>${route.route_length_m.toFixed(1)} m</span>
        <span>${route.longest_overtaking_corridor_m.toFixed(1)} m corridor</span>
      </div>
      <div class="route-meta">
        <span>J ${route.junction_count}</span>
        <span>TL ${route.traffic_light_count}</span>
        <span>TE ${route.topology_event_count}</span>
        ${route.duplicate_warning ? '<span class="pill second">Duplicate warning</span>' : ""}
      </div>
    `;
    list.appendChild(item);
  });
}

async function selectRoute(routeId) {
  state.currentRouteId = routeId;
  renderRouteList();
  const route = routeSummary(routeId);
  if (!route) {
    return;
  }
  state.currentRouteData = await fetchJson(route.route_review_data_path);
  renderMap();
  renderFacts(route, state.currentRouteData);
  renderReviewControls(route);
  renderReviewHistory(route.route_id);
}

function renderFacts(route, routeData) {
  const facts = {
    "Route ID": route.route_id,
    "Automatic status": route.automatic_status,
    "Route length": `${route.route_length_m.toFixed(1)} m`,
    "Dense sample count": route.dense_sample_count,
    "Max sample spacing": `${route.maximum_sample_spacing_m.toFixed(2)} m`,
    "Rightmost-lane start": yesNo(route.rightmost_lane_start),
    "Corridor count": route.overtaking_corridor_count,
    "Longest corridor": `${route.longest_overtaking_corridor_m.toFixed(1)} m`,
    "Corridor percentage": `${route.overtaking_distance_percentage.toFixed(1)} %`,
    "Junction count": route.junction_count,
    "Traffic-light count": route.traffic_light_count,
    "Curvature max": route.curvature_smoothed_max.toFixed(3),
    "Topology events": route.topology_event_count,
    "Duplicate group": route.duplicate_group_id || "None",
    "Nearest similar route": route.nearest_similar_route_id || "None",
    "Similarity score": route.similarity_score.toFixed(3),
    "Warnings": route.automatic_warnings.join(", ") || "None",
    "Failure reasons": route.automatic_failure_reasons.join(", ") || "None",
  };
  const container = document.getElementById("route-facts");
  container.innerHTML = "";
  Object.entries(facts).forEach(([label, value]) => {
    const box = document.createElement("div");
    box.className = "fact-box";
    box.innerHTML = `<div class="fact-label">${label}</div><div class="fact-value">${value}</div>`;
    container.appendChild(box);
  });
}

function renderReviewControls(route) {
  const review = latestReview(route.route_id);
  const autoInvalid = route.automatic_status === "AUTO_INVALID";
  setSelectValue("manual-decision", review ? review.decision : "UNREVIEWED");
  setSelectValue("manual-difficulty", review ? review.difficulty || "" : "");
  document.getElementById("manual-reviewer").value = review ? review.reviewer || "Abdelatif" : "Abdelatif";
  setSelectValue("manual-confidence", review ? review.confidence || "" : "");
  setSelectValue("manual-duplicate-decision", review ? review.duplicate_decision || "UNSPECIFIED" : "UNSPECIFIED");
  document.getElementById("manual-comment").value = review ? review.comment || "" : "";
  document.getElementById("duplicate-decision-group").style.display = route.duplicate_warning ? "block" : "none";
  const checkedChallenges = new Set(review ? review.primary_challenges || [] : []);
  document.querySelectorAll(".challenge-option input").forEach((checkbox) => {
    checkbox.checked = checkedChallenges.has(checkbox.value);
    checkbox.disabled = autoInvalid;
  });
  [
    "manual-decision",
    "manual-difficulty",
    "manual-reviewer",
    "manual-confidence",
    "manual-duplicate-decision",
    "manual-comment",
    "save-review-btn",
  ].forEach((id) => {
    document.getElementById(id).disabled = autoInvalid;
  });
  if (autoInvalid) {
    showValidationMessage("AUTO_INVALID routes cannot be manually accepted. Review the technical failure reasons only.", false);
  } else {
    showValidationMessage("", true);
  }
}

function renderReviewHistory(routeId) {
  const container = document.getElementById("review-history");
  const record = reviewRecord(routeId);
  const reviews = record ? record.reviews || [] : [];
  container.innerHTML = "";
  if (reviews.length === 0) {
    container.innerHTML = '<div class="empty-state">No review history yet.</div>';
    return;
  }
  reviews.slice().reverse().forEach((review) => {
    const div = document.createElement("div");
    div.className = "history-entry";
    div.innerHTML = `
      <div class="meta">${review.timestamp} · ${review.reviewer} · ${review.decision}${review.difficulty ? ` · ${review.difficulty}` : ""}</div>
      <div>${escapeHtml(review.comment || "No comment provided.")}</div>
    `;
    container.appendChild(div);
  });
}

function renderMap() {
  const container = document.getElementById("map-container");
  const emptyState = document.getElementById("map-empty-state");
  emptyState.style.display = "none";
  container.innerHTML = "";
  const geometry = state.currentRouteData.svg_geometry;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${geometry.view_width} ${geometry.view_height}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  svg.dataset.baseViewBox = svg.getAttribute("viewBox");
  appendRouteLayer(svg, [ { points: geometry.route, tooltip: "Full drivable route" } ], "#1f77ff", 2.8, "route");
  appendRouteLayer(svg, geometry.corridors, "#1e9d48", 4.0, "corridors");
  appendRouteLayer(svg, geometry.no_overtake, "#d62728", 3.6, "no_overtake");
  appendRouteLayer(svg, geometry.junction, "#ff8c00", 3.0, "junction");
  appendRouteLayer(svg, geometry.traffic_light, "#ff8c00", 3.0, "traffic_light");
  appendRouteLayer(svg, geometry.curve, "#ffb347", 3.0, "curve");
  appendRouteLayer(svg, geometry.lane_ending, "#7d3cb5", 3.0, "lane_ending");
  appendRouteLayer(svg, geometry.merge_split, "#7d3cb5", 3.0, "merge_split");
  appendMarkers(svg, geometry);
  container.appendChild(svg);
  updateLayerVisibility();
  installSvgInteractions(svg);
  state.svgRuntime = { svg };

  const route = routeSummary(state.currentRouteId);
  document.getElementById("download-svg-link").href = route.route_map_svg_path;
  document.getElementById("download-png-link").href = route.route_map_png_path;
}

function appendRouteLayer(svg, segments, color, width, layerKey) {
  const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
  group.setAttribute("data-layer-key", layerKey);
  segments.forEach((segment) => {
    const polyline = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    polyline.setAttribute("points", segment.points.map((point) => `${point.svg_x},${point.svg_y}`).join(" "));
    polyline.setAttribute("fill", "none");
    polyline.setAttribute("stroke", color);
    polyline.setAttribute("stroke-width", String(width));
    polyline.setAttribute("stroke-linecap", "round");
    polyline.setAttribute("stroke-linejoin", "round");
    const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
    title.textContent = segment.tooltip || layerKey;
    polyline.appendChild(title);
    group.appendChild(polyline);
  });
  svg.appendChild(group);
}

function appendMarkers(svg, geometry) {
  const markers = [
    { marker: geometry.start_marker, color: "#000000", size: 5, text: "Start" },
    { marker: geometry.destination_marker, color: "#d62728", size: 6, text: "Destination" },
    { marker: geometry.ego_spawn_marker, color: "#444444", size: 4.5, text: "Ego spawn" },
  ];
  if (geometry.lead_spawn_marker) {
    markers.push({ marker: geometry.lead_spawn_marker, color: "#6a0dad", size: 5, text: "Lead spawn" });
  }
  markers.forEach(({ marker, color, size, text }) => {
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("cx", marker.svg_x);
    circle.setAttribute("cy", marker.svg_y);
    circle.setAttribute("r", size);
    circle.setAttribute("fill", color);
    const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
    title.textContent = marker.label || text;
    circle.appendChild(title);
    svg.appendChild(circle);
  });
  geometry.distance_markers.forEach((marker) => {
    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("x", marker.svg_x + 4);
    text.setAttribute("y", marker.svg_y - 4);
    text.setAttribute("font-size", "11");
    text.setAttribute("fill", "#4f5f52");
    text.textContent = marker.label;
    svg.appendChild(text);
  });
}

function buildChallengeCheckboxes() {
  const container = document.getElementById("challenge-checkboxes");
  PRIMARY_CHALLENGES.forEach((challenge) => {
    const label = document.createElement("label");
    label.className = "challenge-option";
    label.innerHTML = `<input type="checkbox" value="${challenge}"><span>${challenge}</span>`;
    container.appendChild(label);
  });
}

function buildLayerToggles() {
  const container = document.getElementById("layer-toggles");
  container.innerHTML = "";
  LAYERS.forEach((layer) => {
    const label = document.createElement("label");
    label.className = "layer-toggle";
    label.innerHTML = `<input type="checkbox" data-layer-key="${layer.key}" checked><span>${layer.label}</span>`;
    const checkbox = label.querySelector("input");
    checkbox.addEventListener("change", () => {
      state.layerVisibility[layer.key] = checkbox.checked;
      updateLayerVisibility();
    });
    container.appendChild(label);
  });
}

function updateLayerVisibility() {
  if (!state.svgRuntime || !state.svgRuntime.svg) {
    return;
  }
  state.svgRuntime.svg.querySelectorAll("[data-layer-key]").forEach((group) => {
    const key = group.getAttribute("data-layer-key");
    group.style.display = state.layerVisibility[key] === false ? "none" : "inline";
  });
}

function installSvgInteractions(svg) {
  let panStart = null;
  svg.addEventListener("wheel", (event) => {
    event.preventDefault();
    const viewBox = svg.viewBox.baseVal;
    const scale = event.deltaY < 0 ? 0.9 : 1.1;
    const mouse = svgPoint(svg, event.clientX, event.clientY);
    const newWidth = viewBox.width * scale;
    const newHeight = viewBox.height * scale;
    viewBox.x = mouse.x - ((mouse.x - viewBox.x) * newWidth) / viewBox.width;
    viewBox.y = mouse.y - ((mouse.y - viewBox.y) * newHeight) / viewBox.height;
    viewBox.width = newWidth;
    viewBox.height = newHeight;
  }, { passive: false });
  svg.addEventListener("mousedown", (event) => {
    panStart = { point: svgPoint(svg, event.clientX, event.clientY), viewBox: { ...svg.viewBox.baseVal } };
  });
  window.addEventListener("mousemove", (event) => {
    if (!panStart) {
      return;
    }
    const current = svgPoint(svg, event.clientX, event.clientY);
    const dx = panStart.point.x - current.x;
    const dy = panStart.point.y - current.y;
    const viewBox = svg.viewBox.baseVal;
    viewBox.x = panStart.viewBox.x + dx;
    viewBox.y = panStart.viewBox.y + dy;
  });
  window.addEventListener("mouseup", () => {
    panStart = null;
  });
}

function svgPoint(svg, clientX, clientY) {
  const point = svg.createSVGPoint();
  point.x = clientX;
  point.y = clientY;
  return point.matrixTransform(svg.getScreenCTM().inverse());
}

function resetSvgViewBox() {
  if (!state.svgRuntime || !state.svgRuntime.svg) {
    return;
  }
  const svg = state.svgRuntime.svg;
  const baseViewBox = svg.dataset.baseViewBox;
  svg.setAttribute("viewBox", baseViewBox);
}

function openFullscreenMap() {
  const card = document.getElementById("map-card");
  if (card.requestFullscreen) {
    card.requestFullscreen();
  }
}

function saveCurrentReview() {
  const route = routeSummary(state.currentRouteId);
  if (!route || route.automatic_status === "AUTO_INVALID") {
    return;
  }
  const payload = readReviewForm();
  const validation = validateReviewPayload(route, payload);
  if (!validation.ok) {
    showValidationMessage(validation.message, false);
    return;
  }
  const record = reviewRecord(route.route_id);
  const reviewEntry = {
    reviewer: payload.reviewer,
    decision: payload.decision,
    difficulty: payload.difficulty,
    primary_challenges: payload.primaryChallenges,
    duplicate_decision: payload.duplicateDecision,
    comment: payload.comment,
    confidence: payload.confidence,
    timestamp: new Date().toISOString(),
    version: state.manifest.review_version,
  };
  record.reviews = record.reviews || [];
  record.reviews.push(reviewEntry);
  persistReviewBundle();
  renderSummary();
  renderRouteList();
  renderReviewHistory(route.route_id);
  showValidationMessage("Review entry saved locally.", true);
}

function readReviewForm() {
  return {
    decision: document.getElementById("manual-decision").value,
    difficulty: document.getElementById("manual-difficulty").value,
    reviewer: document.getElementById("manual-reviewer").value.trim() || "Abdelatif",
    confidence: document.getElementById("manual-confidence").value,
    duplicateDecision: document.getElementById("manual-duplicate-decision").value,
    comment: document.getElementById("manual-comment").value.trim(),
    primaryChallenges: Array.from(document.querySelectorAll(".challenge-option input:checked")).map((input) => input.value),
  };
}

function validateReviewPayload(route, payload) {
  if (payload.decision === "UNREVIEWED") {
    return { ok: false, message: "Choose ACCEPT, REJECT, or NEEDS_SECOND_REVIEW before saving." };
  }
  if (payload.decision === "ACCEPT") {
    if (!payload.difficulty) {
      return { ok: false, message: "Accepted routes require EASY, MEDIUM, or HARD." };
    }
    if (payload.primaryChallenges.length === 0 && !payload.comment) {
      return { ok: false, message: "Accepted routes require a comment or at least one primary challenge." };
    }
    if (route.duplicate_warning && payload.duplicateDecision === "UNSPECIFIED") {
      return { ok: false, message: "Accepted duplicate-warning routes require a duplicate decision." };
    }
  }
  if (payload.decision === "REJECT" && payload.difficulty) {
    return { ok: false, message: "Rejected routes should not carry a difficulty label." };
  }
  if (payload.decision === "NEEDS_SECOND_REVIEW" && !payload.comment) {
    return { ok: false, message: "Routes marked for second review need a comment explaining the uncertainty." };
  }
  return { ok: true, message: "" };
}

function copyCarlaCommand() {
  const route = routeSummary(state.currentRouteId);
  if (!route) {
    return;
  }
  navigator.clipboard.writeText(route.carla_validation_command).then(() => {
    showValidationMessage("CARLA validation command copied to clipboard.", true);
  }).catch(() => {
    showValidationMessage("Could not copy command. Select and copy it manually from the route facts.", false);
  });
}

function exportJson() {
  const payload = JSON.stringify(state.reviewBundle, null, 2);
  downloadText("manual_route_reviews.json", payload, "application/json");
}

function exportCsv() {
  const rows = reviewRowsForExport();
  const headers = Object.keys(rows[0] || { route_id: "", manual_status: "" });
  const lines = [headers.join(",")];
  rows.forEach((row) => {
    lines.push(headers.map((header) => csvCell(row[header])).join(","));
  });
  downloadText("manual_route_reviews.csv", lines.join("\n"), "text/csv");
}

function exportSummary() {
  downloadText("manual_review_summary.json", JSON.stringify(summarize(), null, 2), "application/json");
}

async function importJson(event) {
  const file = event.target.files[0];
  if (!file) {
    return;
  }
  const text = await file.text();
  const payload = JSON.parse(text);
  if (!payload || !Array.isArray(payload.routes)) {
    showValidationMessage("Imported file is not a valid review bundle.", false);
    return;
  }
  state.reviewBundle = payload;
  normalizeReviewBundle(state.reviewBundle, state.manifest);
  persistReviewBundle();
  renderAll();
  showValidationMessage("Review bundle imported.", true);
}

function resetReviews() {
  if (!window.confirm("Reset all local review progress for this review set?")) {
    return;
  }
  state.reviewBundle = buildEmptyReviewBundle(state.manifest);
  persistReviewBundle();
  renderAll();
  showValidationMessage("Local review data reset.", true);
}

function summarize() {
  const autoValidCount = state.manifest.auto_valid_count;
  const autoInvalidCount = state.manifest.auto_invalid_count;
  let reviewedRoutes = 0;
  let reviewedAutoValidRoutes = 0;
  let acceptedRoutes = 0;
  let rejectedRoutes = 0;
  let easyCount = 0;
  let mediumCount = 0;
  let hardCount = 0;
  state.manifest.routes.forEach((route) => {
    const review = latestReview(route.route_id);
    if (!review) {
      return;
    }
    reviewedRoutes += 1;
    if (route.automatic_status === "AUTO_VALID") {
      reviewedAutoValidRoutes += 1;
    }
    if (review.decision === "ACCEPT") {
      acceptedRoutes += 1;
      if (review.difficulty === "EASY") easyCount += 1;
      if (review.difficulty === "MEDIUM") mediumCount += 1;
      if (review.difficulty === "HARD") hardCount += 1;
    } else if (review.decision === "REJECT") {
      rejectedRoutes += 1;
    }
  });
  return {
    totalRoutes: state.manifest.total_routes,
    reviewedRoutes,
    reviewedAutoValidRoutes,
    acceptedRoutes,
    rejectedRoutes,
    easyCount,
    mediumCount,
    hardCount,
    remainingRoutes: state.manifest.total_routes - reviewedRoutes,
    autoValidCount,
    autoInvalidCount,
  };
}

function filteredRoutes() {
  const routes = state.manifest.routes.slice();
  const lookup = reviewLookup();
  return routes
    .filter((route) => {
      const latest = lookup.get(route.route_id);
      const decision = latest ? latest.decision : "UNREVIEWED";
      const difficulty = latest ? latest.difficulty : "";
      if (state.search && !route.route_id.toLowerCase().includes(state.search)) {
        return false;
      }
      switch (state.filter) {
        case "Unreviewed":
          return decision === "UNREVIEWED";
        case "Accepted":
          return decision === "ACCEPT";
        case "Rejected":
          return decision === "REJECT";
        case "EASY":
        case "MEDIUM":
        case "HARD":
          return difficulty === state.filter;
        case "Technical warnings":
          return route.automatic_warnings.length > 0;
        case "Duplicate warning":
          return route.duplicate_warning;
        default:
          return true;
      }
    })
    .sort((left, right) => compareRoutes(left, right, state.sort));
}

function compareRoutes(left, right, sortKey) {
  if (sortKey === "route_id") {
    return left.route_id.localeCompare(right.route_id);
  }
  return Number(right[sortKey] || 0) - Number(left[sortKey] || 0);
}

function routeSummary(routeId) {
  return state.manifest.routes.find((route) => route.route_id === routeId);
}

function reviewRecord(routeId) {
  return state.reviewBundle.routes.find((route) => route.route_id === routeId);
}

function latestReview(routeId) {
  const record = reviewRecord(routeId);
  if (!record || !Array.isArray(record.reviews) || record.reviews.length === 0) {
    return null;
  }
  return record.reviews[record.reviews.length - 1];
}

function reviewLookup() {
  const lookup = new Map();
  state.reviewBundle.routes.forEach((record) => {
    const latest = record.reviews && record.reviews.length > 0 ? record.reviews[record.reviews.length - 1] : null;
    lookup.set(record.route_id, latest);
  });
  return lookup;
}

function buildEmptyReviewBundle(manifest) {
  return {
    review_version: manifest.review_version,
    generated_at_utc: new Date().toISOString(),
    route_bank_root: manifest.route_bank_root,
    routes: manifest.routes.map((route) => ({
      route_id: route.route_id,
      map: route.map_name,
      automatic_status: route.automatic_status,
      automatic_failure_reasons: route.automatic_failure_reasons.slice(),
      automatic_warnings: route.automatic_warnings.slice(),
      route_map_path: route.route_map_svg_path,
      route_artifact_path: route.route_artifact_path,
      route_definition_path: route.route_definition_path,
      duplicate_warning: route.duplicate_warning,
      duplicate_group_id: route.duplicate_group_id,
      nearest_similar_route_id: route.nearest_similar_route_id,
      similarity_score: route.similarity_score,
      warning_threshold: route.warning_threshold,
      reviews: [],
    })),
  };
}

function normalizeReviewBundle(bundle, manifest) {
  const byId = new Map(bundle.routes.map((route) => [route.route_id, route]));
  manifest.routes.forEach((route) => {
    if (!byId.has(route.route_id)) {
      bundle.routes.push({
        route_id: route.route_id,
        map: route.map_name,
        automatic_status: route.automatic_status,
        automatic_failure_reasons: route.automatic_failure_reasons.slice(),
        automatic_warnings: route.automatic_warnings.slice(),
        route_map_path: route.route_map_svg_path,
        route_artifact_path: route.route_artifact_path,
        route_definition_path: route.route_definition_path,
        duplicate_warning: route.duplicate_warning,
        duplicate_group_id: route.duplicate_group_id,
        nearest_similar_route_id: route.nearest_similar_route_id,
        similarity_score: route.similarity_score,
        warning_threshold: route.warning_threshold,
        reviews: [],
      });
    }
  });
}

function persistReviewBundle() {
  localStorage.setItem(storageKey(), JSON.stringify(state.reviewBundle));
}

function loadStoredReviewBundle() {
  const raw = localStorage.getItem(storageKey());
  if (!raw) {
    return null;
  }
  try {
    return JSON.parse(raw);
  } catch (error) {
    console.warn("Failed to parse stored review bundle", error);
    return null;
  }
}

function storageKey() {
  return `phase3-route-review:${window.location.pathname}`;
}

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${path}: ${response.status}`);
  }
  return response.json();
}

function populateSelect(id, values) {
  const select = document.getElementById(id);
  select.innerHTML = "";
  values.forEach((value) => addOption(select, value, value || "Unassigned"));
}

function addOption(select, value, label) {
  const option = document.createElement("option");
  option.value = value;
  option.textContent = label;
  select.appendChild(option);
}

function setSelectValue(id, value) {
  const select = document.getElementById(id);
  select.value = value;
}

function downloadText(filename, text, mimeType) {
  const blob = new Blob([text], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

function reviewRowsForExport() {
  return state.reviewBundle.routes.map((record) => {
    const latest = record.reviews && record.reviews.length > 0 ? record.reviews[record.reviews.length - 1] : {};
    return {
      route_id: record.route_id,
      map: record.map,
      automatic_status: record.automatic_status,
      automatic_failure_reasons: (record.automatic_failure_reasons || []).join(";"),
      automatic_warnings: (record.automatic_warnings || []).join(";"),
      manual_status: latest.decision || "",
      manual_difficulty: latest.difficulty || "",
      primary_challenges: (latest.primary_challenges || []).join(";"),
      duplicate_decision: latest.duplicate_decision || "",
      review_comment: latest.comment || "",
      reviewer: latest.reviewer || "",
      review_confidence: latest.confidence || "",
      review_timestamp: latest.timestamp || "",
      review_version: state.manifest.review_version,
      route_map_path: record.route_map_path,
      route_artifact_path: record.route_artifact_path,
      duplicate_warning: record.duplicate_warning,
      nearest_similar_route_id: record.nearest_similar_route_id,
      similarity_score: record.similarity_score,
    };
  });
}

function showValidationMessage(message, success) {
  const node = document.getElementById("validation-message");
  node.textContent = message;
  node.className = `validation-message ${success ? "success" : "error"}`;
}

function csvCell(value) {
  const text = value == null ? "" : String(value);
  return `"${text.replace(/"/g, '""')}"`;
}

function manualStatusClass(status) {
  if (status === "ACCEPT") return "accept";
  if (status === "REJECT") return "reject";
  if (status === "NEEDS_SECOND_REVIEW") return "second";
  return "neutral";
}

function yesNo(value) {
  return value ? "YES" : "NO";
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}
