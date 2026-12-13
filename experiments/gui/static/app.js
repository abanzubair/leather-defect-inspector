(() => {
  "use strict";

  const UI_MODE_STORAGE_KEY = "ldp_ui_mode";

  const state = {
    uiMode: "simple",
    presets: [],
    sourceMode: "sample",
    currentImageUri: null,
    currentImageWidth: 0,
    currentImageHeight: 0,
    capturedBlob: null,
    webcamStream: null,
    lastResult: null,
    pickMode: null, // "homog" | "roi" | "bg" | null
    pickPoints: [],
    calibration: null,
    lastNesting: null,
    nestingSubView: "grid",
    lastInspectSourceKey: null,
  };

  const els = {
    deviceBadge: document.getElementById("device-badge"),
    calBadge: document.getElementById("cal-badge"),
    modelsBadge: document.getElementById("models-badge"),
    unloadModelsBtn: document.getElementById("unload-models-btn"),
    statusLive: document.getElementById("status-live"),
    modeBtns: Array.from(document.querySelectorAll("[data-ui-mode-btn]")),
    inspectForm: document.getElementById("inspect-form"),
    calForm: document.getElementById("calibration-form"),
    gcodeForm: document.getElementById("gcode-form"),

    sourceTabs: Array.from(document.querySelectorAll("[data-source-mode]")),
    sourcePanels: {
      sample: document.getElementById("src-panel-sample"),
      upload: document.getElementById("src-panel-upload"),
      camera: document.getElementById("src-panel-camera"),
    },
    sampleSelect: document.getElementById("sample-select"),
    loadSampleBtn: document.getElementById("load-sample-btn"),
    imageFile: document.getElementById("image-file"),
    referenceFile: document.getElementById("reference-file"),

    webcamVideo: document.getElementById("webcam-video"),
    cameraHint: document.getElementById("camera-hint"),
    startWebcamBtn: document.getElementById("start-webcam-btn"),
    captureWebcamBtn: document.getElementById("capture-webcam-btn"),
    cvCamIndex: document.getElementById("cv-cam-index"),
    grabCvCamBtn: document.getElementById("grab-cv-cam-btn"),

    presetSelect: document.getElementById("preset-select"),
    presetDesc: document.getElementById("preset-desc"),
    hideMethodSelect: document.getElementById("hide-method-select"),
    rfdetrConf: document.getElementById("rfdetr-conf"),
    dinov2Thresh: document.getElementById("dinov2-thresh"),
    sam3Thresh: document.getElementById("sam3-thresh"),
    fusionConf: document.getElementById("fusion-conf"),
    runInspectBtn: document.getElementById("run-inspect-btn"),

    calPxPerMm: document.getElementById("cal-px-per-mm"),
    calBedW: document.getElementById("cal-bed-w"),
    calBedH: document.getElementById("cal-bed-h"),
    calBeltDx: document.getElementById("cal-belt-dx"),
    calBeltDy: document.getElementById("cal-belt-dy"),
    calPlotOx: document.getElementById("cal-plot-ox"),
    calPlotOy: document.getElementById("cal-plot-oy"),
    calSwapXy: document.getElementById("cal-swap-xy"),
    calFlipX: document.getElementById("cal-flip-x"),
    calFlipY: document.getElementById("cal-flip-y"),
    homogWMm: document.getElementById("homog-w-mm"),
    homogHMm: document.getElementById("homog-h-mm"),
    pickHomogBtn: document.getElementById("pick-homog-btn"),
    clearHomogBtn: document.getElementById("clear-homog-btn"),
    homogStatus: document.getElementById("homog-status"),
    pickRoiBtn: document.getElementById("pick-roi-btn"),
    pickBgBtn: document.getElementById("pick-bg-btn"),
    emptyBeltFile: document.getElementById("empty-belt-file"),
    beltCalStatus: document.getElementById("belt-cal-status"),
    resetCalBtn: document.getElementById("reset-cal-btn"),

    gcPenMode: document.getElementById("gc-pen-mode"),
    gcMarkStyle: document.getElementById("gc-mark-style"),
    gcMargin: document.getElementById("gc-margin"),
    gcCircleR: document.getElementById("gc-circle-r"),
    gcTravelFeed: document.getElementById("gc-travel-feed"),
    gcMarkFeed: document.getElementById("gc-mark-feed"),
    gcZUp: document.getElementById("gc-z-up"),
    gcZDown: document.getElementById("gc-z-down"),
    gcOptOrder: document.getElementById("gc-opt-order"),
    gcClampBed: document.getElementById("gc-clamp-bed"),
    gcReturnHome: document.getElementById("gc-return-home"),
    regenGcodeBtn: document.getElementById("regen-gcode-btn"),

    kpiStatus: document.getElementById("kpi-status"),
    kpiDefects: document.getElementById("kpi-defects"),
    kpiUsable: document.getElementById("kpi-usable"),
    kpiHide: document.getElementById("kpi-hide"),
    kpiPerf: document.getElementById("kpi-perf"),

    viewTabs: Array.from(document.querySelectorAll("[data-view]")),
    viewPanels: {
      hud: document.getElementById("view-panel-hud"),
      anomaly: document.getElementById("view-panel-anomaly"),
      toolpath: document.getElementById("view-panel-toolpath"),
      gcode: document.getElementById("view-panel-gcode"),
      nesting: document.getElementById("view-panel-nesting"),
    },

    nestingModeSelect: document.getElementById("nesting-mode-select"),
    nestingStrictLabel: document.getElementById("nesting-strict-label"),
    nestingStrictSelect: document.getElementById("nesting-strict-select"),
    nestingPermissiveWrap: document.getElementById("nesting-permissive-wrap"),
    nestingPermissiveSelect: document.getElementById("nesting-permissive-select"),
    nestingShapeSelect: document.getElementById("nesting-shape-select"),
    nestingAngleStep: document.getElementById("nesting-angle-step"),
    nestingPasses: document.getElementById("nesting-passes"),
    nestingDropoutP: document.getElementById("nesting-dropout-p"),
    runNestingBtn: document.getElementById("run-nesting-btn"),
    nestingViewSwitch: document.getElementById("nesting-view-switch"),
    nestingOnlyStrictBtn: document.getElementById("nesting-only-strict-btn"),
    nestingOnlyPermBtn: document.getElementById("nesting-only-perm-btn"),
    nestingSwitchBtns: Array.from(document.querySelectorAll("[data-nesting-view]")),
    nestingSummary: document.getElementById("nesting-summary"),
    nestingImg: document.getElementById("nesting-img"),
    nestingEmpty: document.getElementById("nesting-empty"),
    nestingTbody: document.getElementById("nesting-tbody"),

    downloadGcodeBtn: document.getElementById("download-gcode-btn"),
    copyGcodeBtn: document.getElementById("copy-gcode-btn"),
    downloadJsonBtn: document.getElementById("download-json-btn"),

    pickBanner: document.getElementById("canvas-pick-banner"),
    pickText: document.getElementById("canvas-pick-text"),
    cancelPickBtn: document.getElementById("cancel-pick-btn"),
    cameraCanvas: document.getElementById("camera-canvas"),
    anomalyImg: document.getElementById("anomaly-img"),
    anomalyEmpty: document.getElementById("anomaly-empty"),
    toolpathSummary: document.getElementById("toolpath-summary"),
    plotterCanvas: document.getElementById("plotter-canvas"),
    gcodeStatsText: document.getElementById("gcode-stats-text"),
    gcodeOutput: document.getElementById("gcode-output"),
    targetsTbody: document.getElementById("targets-tbody"),
  };

  function setStatus(text, tone = "ok") {
    els.statusLive.textContent = text;
    els.statusLive.dataset.tone = tone;
  }

  function syncKpiStatusDisplay(data) {
    if (!data) return;
    if (state.uiMode === "simple") {
      els.kpiStatus.textContent = data.total_defects > 0 ? "Defects Found" : "Clean";
    } else {
      els.kpiStatus.textContent = data.status;
    }
    els.kpiStatus.dataset.tone = data.total_defects > 0 ? "warn" : "ok";
  }

  function setUiMode(mode, { persist = true } = {}) {
    const normalized = mode === "advanced" ? "advanced" : "simple";
    state.uiMode = normalized;
    document.body.dataset.uiMode = normalized;
    for (const btn of els.modeBtns) {
      btn.setAttribute("aria-pressed", String(btn.dataset.uiModeBtn === normalized));
    }
    if (persist) {
      try {
        window.localStorage.setItem(UI_MODE_STORAGE_KEY, normalized);
      } catch (_) {
        // Ignore storage errors in restricted contexts
      }
    }
    if (normalized === "simple") {
      if (state.pickMode) cancelPickMode();
      switchView("hud");
    }
    if (state.lastResult) {
      syncKpiStatusDisplay(state.lastResult);
    }
  }

  function syncModelStatusUI(ms) {
    if (!ms || !ms.loaded) {
      els.modelsBadge.textContent = "Models: unloaded";
      els.unloadModelsBtn.disabled = true;
      return;
    }
    const stageCount = Array.isArray(ms.stages) ? ms.stages.length : 0;
    const label = ms.preset || "nesting";
    els.modelsBadge.textContent = `Models: ${label} (${stageCount} loaded | ${Math.round(ms.rss_mb || 0)} MB)`;
    els.unloadModelsBtn.disabled = false;
  }

  function switchSourceMode(mode) {
    state.sourceMode = mode;
    for (const tab of els.sourceTabs) {
      const active = tab.dataset.sourceMode === mode;
      tab.setAttribute("aria-selected", String(active));
    }
    for (const [k, panel] of Object.entries(els.sourcePanels)) {
      panel.hidden = k !== mode;
    }
  }

  function switchView(view) {
    for (const tab of els.viewTabs) {
      const active = tab.dataset.view === view;
      tab.setAttribute("aria-selected", String(active));
    }
    for (const [k, panel] of Object.entries(els.viewPanels)) {
      panel.hidden = k !== view;
    }
    if (view === "toolpath") {
      drawPlotterBed();
    }
  }

  function syncCalibrationUI(cal) {
    state.calibration = cal;
    els.calPxPerMm.value = cal.px_per_mm;
    els.calBedW.value = cal.bed_width_mm;
    els.calBedH.value = cal.bed_height_mm;
    els.calBeltDx.value = cal.belt_travel_mm[0];
    els.calBeltDy.value = cal.belt_travel_mm[1];
    els.calPlotOx.value = cal.plotter_offset_mm[0];
    els.calPlotOy.value = cal.plotter_offset_mm[1];
    els.calSwapXy.checked = Boolean(cal.swap_xy);
    els.calFlipX.checked = Boolean(cal.flip_x);
    els.calFlipY.checked = Boolean(cal.flip_y);

    const hasHomog = Boolean(cal.homography_px_to_mm);
    els.homogStatus.textContent = hasHomog
      ? `Homography active (${cal.homography_width_mm}x${cal.homography_height_mm} mm)`
      : "Homography: off (using px/mm)";
    const parts = [];
    if (cal.has_empty_belt) parts.push("Empty belt saved");
    if (cal.bg_color) parts.push(`Belt RGB(${cal.bg_color.join(",")})`);
    if (cal.belt_roi_points) parts.push(`ROI (${cal.belt_roi_points.length} pts)`);
    els.beltCalStatus.textContent = parts.length ? parts.join(" | ") : "Empty belt: not set";
    els.calBadge.textContent = hasHomog
      ? `Homography | Belt (${cal.belt_travel_mm[0]}, ${cal.belt_travel_mm[1]}) mm`
      : `${cal.px_per_mm} px/mm | Belt (${cal.belt_travel_mm[0]}, ${cal.belt_travel_mm[1]}) mm`;
  }

  function gatherCalibrationPayload(extra = {}) {
    return {
      px_per_mm: parseFloat(els.calPxPerMm.value) || 2.0,
      bed_width_mm: parseFloat(els.calBedW.value) || 600.0,
      bed_height_mm: parseFloat(els.calBedH.value) || 600.0,
      belt_travel_mm: [
        parseFloat(els.calBeltDx.value) || 0.0,
        parseFloat(els.calBeltDy.value) || 0.0,
      ],
      plotter_offset_mm: [
        parseFloat(els.calPlotOx.value) || 0.0,
        parseFloat(els.calPlotOy.value) || 0.0,
      ],
      swap_xy: els.calSwapXy.checked,
      flip_x: els.calFlipX.checked,
      flip_y: els.calFlipY.checked,
      ...extra,
    };
  }

  function gatherGcodeSettings() {
    const penMode = els.gcPenMode.value;
    const zUp = parseFloat(els.gcZUp.value);
    const zDown = parseFloat(els.gcZDown.value);
    const rVal = parseFloat(els.gcCircleR.value) || 10.0;
    return {
      pen_mode: penMode,
      mark_style: els.gcMarkStyle.value,
      margin_mm: parseFloat(els.gcMargin.value) || 0.0,
      circle_radius_mm: rVal,
      crosshair_size_mm: rVal * 1.2,
      travel_feed_mm_min: parseFloat(els.gcTravelFeed.value) || 3000.0,
      mark_feed_mm_min: parseFloat(els.gcMarkFeed.value) || 1200.0,
      z_up_mm: Number.isFinite(zUp) ? zUp : 5.0,
      z_down_mm: Number.isFinite(zDown) ? zDown : 0.0,
      spindle_up: penMode === "z_axis" ? 0 : Math.max(0, Math.round(Number.isFinite(zUp) ? zUp : 0)),
      spindle_down: penMode === "z_axis" ? 255 : Math.max(0, Math.round(Number.isFinite(zDown) ? zDown : 255)),
      optimize_order: els.gcOptOrder.checked,
      clamp_to_bed: els.gcClampBed.checked,
      return_home: els.gcReturnHome.checked,
    };
  }

  function drawCameraCanvas() {
    const canvas = els.cameraCanvas;
    const ctx = canvas.getContext("2d");
    if (!state.currentImageUri) {
      canvas.width = 760;
      canvas.height = 420;
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#475569";
      ctx.font = "15px system-ui";
      ctx.textAlign = "center";
      ctx.fillText("Select a sample hide, upload a frame, or capture from camera", canvas.width / 2, canvas.height / 2);
      return;
    }

    const img = new Image();
    img.onload = () => {
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      state.currentImageWidth = img.naturalWidth;
      state.currentImageHeight = img.naturalHeight;
      ctx.drawImage(img, 0, 0);

      // Draw picked points if active
      if (state.pickPoints.length > 0) {
        ctx.strokeStyle = "#ffd400";
        ctx.fillStyle = "#ffd400";
        ctx.lineWidth = Math.max(2, canvas.width / 400);
        ctx.beginPath();
        state.pickPoints.forEach((pt, idx) => {
          if (idx === 0) ctx.moveTo(pt[0], pt[1]);
          else ctx.lineTo(pt[0], pt[1]);
        });
        if (state.pickPoints.length >= 3) ctx.closePath();
        ctx.stroke();

        const r = Math.max(6, canvas.width / 120);
        state.pickPoints.forEach((pt, idx) => {
          ctx.beginPath();
          ctx.arc(pt[0], pt[1], r, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#000";
          ctx.font = `bold ${Math.max(12, Math.round(r * 1.4))}px system-ui`;
          ctx.fillText(String(idx + 1), pt[0] + r + 3, pt[1] + 4);
          ctx.fillStyle = "#ffd400";
        });
      }
    };
    img.src = state.currentImageUri;
  }

  function drawPlotterBed() {
    const canvas = els.plotterCanvas;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, W, H);

    const cal = state.calibration || { bed_width_mm: 600, bed_height_mm: 600 };
    const bedW = Math.max(10, Number(els.calBedW.value) || cal.bed_width_mm || 600);
    const bedH = Math.max(10, Number(els.calBedH.value) || cal.bed_height_mm || 600);

    const pad = 42;
    const scale = Math.min((W - 2 * pad) / bedW, (H - 2 * pad) / bedH);
    const drawW = bedW * scale;
    const drawH = bedH * scale;
    const ox = (W - drawW) / 2;
    const oy = (H - drawH) / 2;

    const toCanvas = (xmm, ymm) => [ox + xmm * scale, oy + ymm * scale];

    // Grid
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    const step = bedW > 400 ? 100 : 50;
    for (let x = 0; x <= bedW; x += step) {
      const [cx, cy0] = toCanvas(x, 0);
      const [, cy1] = toCanvas(x, bedH);
      ctx.beginPath();
      ctx.moveTo(cx, cy0);
      ctx.lineTo(cx, cy1);
      ctx.stroke();
    }
    for (let y = 0; y <= bedH; y += step) {
      const [cx0, cy] = toCanvas(0, y);
      const [cx1] = toCanvas(bedW, y);
      ctx.beginPath();
      ctx.moveTo(cx0, cy);
      ctx.lineTo(cx1, cy);
      ctx.stroke();
    }

    // Bed outline
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 2;
    ctx.strokeRect(ox, oy, drawW, drawH);

    // Home marker (0,0)
    ctx.fillStyle = "#15803d";
    ctx.beginPath();
    ctx.arc(ox, oy, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#0f172a";
    ctx.font = "12px monospace";
    ctx.fillText("(0,0) Home", ox + 8, oy + 14);
    ctx.fillText(`Bed ${bedW} x ${bedH} mm`, ox + drawW - 140, oy - 10);

    if (!state.lastResult || !state.lastResult.toolpath_segments) return;

    for (const seg of state.lastResult.toolpath_segments) {
      const [x1, y1] = toCanvas(seg.x1, seg.y1);
      const [x2, y2] = toCanvas(seg.x2, seg.y2);
      ctx.beginPath();
      if (seg.type === "rapid") {
        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = "#94a3b8";
        ctx.lineWidth = 1.3;
      } else {
        ctx.setLineDash([]);
        ctx.strokeStyle = "#dc2626";
        ctx.lineWidth = 2.4;
      }
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    for (const d of state.lastResult.defects || []) {
      const [cx, cy] = toCanvas(d.plotter_centroid_mm[0], d.plotter_centroid_mm[1]);
      ctx.fillStyle = d.out_of_bounds ? "#b45309" : "#2563eb";
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#0f172a";
      ctx.font = "bold 12px monospace";
      ctx.fillText(`#${d.defect_id} ${d.label}`, cx + 6, cy - 4);
    }
  }

  function renderDefectTable(defects) {
    if (!defects || defects.length === 0) {
      els.targetsTbody.innerHTML =
        '<tr><td colspan="8" class="empty-cell">' +
        '<span class="adv-only">Clean hide — 0 defects to mark.</span>' +
        '<span class="simple-only">Clean hide — no defects found.</span>' +
        "</td></tr>";
      return;
    }
    els.targetsTbody.innerHTML = "";
    for (const d of defects) {
      const tr = document.createElement("tr");
      const confNum = Number(d.confidence);
      const cells = [
        `#${d.defect_id}`,
        d.label,
        confNum.toFixed(2),
        (d.sources || []).join(", "),
        `(${d.camera_centroid_mm[0].toFixed(1)}, ${d.camera_centroid_mm[1].toFixed(1)})`,
        `(${d.plotter_centroid_mm[0].toFixed(1)}, ${d.plotter_centroid_mm[1].toFixed(1)})`,
        Number(d.area_mm2).toFixed(1),
        d.out_of_bounds ? "CLAMPED (OOB)" : "Inside bed",
      ];
      const advCols = new Set([3, 4, 5, 7]);
      cells.forEach((val, idx) => {
        const td = document.createElement(idx === 0 ? "th" : "td");
        if (idx === 2) {
          const advSpan = document.createElement("span");
          advSpan.className = "adv-only";
          advSpan.textContent = val;
          const simpleSpan = document.createElement("span");
          simpleSpan.className = "simple-only";
          simpleSpan.textContent = `${Math.round(confNum * 100)}%`;
          td.append(advSpan, simpleSpan);
        } else {
          td.textContent = val;
        }
        if (advCols.has(idx)) {
          td.classList.add("col-adv");
        }
        if (idx === 7) {
          td.classList.add(d.out_of_bounds ? "pill-warn" : "pill-ok");
        }
        tr.appendChild(td);
      });
      els.targetsTbody.appendChild(tr);
    }
  }

  function updateGcodeViews(data) {
    els.gcodeOutput.value = data.gcode_text || "";
    const stats = data.gcode_stats || {};
    const oobWarn = stats.out_of_bounds_points > 0 ? ` | WARNING: ${stats.out_of_bounds_points} pts exceeded bed bounds` : "";
    const summary = `Marks: ${stats.defects_marked || 0} | Mark path: ${stats.mark_distance_mm || 0} mm | Rapid travel: ${stats.rapid_distance_mm || 0} mm | Lines: ${stats.line_count || 0}${oobWarn}`;
    els.gcodeStatsText.textContent = summary;
    els.toolpathSummary.textContent = summary;
    renderDefectTable(data.defects || []);
    drawPlotterBed();
  }

  function renderInspectionResponse(data) {
    state.lastResult = data;
    state.currentImageUri = data.hud_image;
    drawCameraCanvas();

    syncKpiStatusDisplay(data);
    els.kpiDefects.textContent = String(data.total_defects);
    els.kpiUsable.textContent = `${data.usable_leather_pct}%`;
    els.kpiHide.textContent = `${data.hide_info.method} (${data.hide_info.hide_area_pct}%)`;
    els.kpiPerf.textContent = `${(data.total_latency_ms / 1000).toFixed(2)}s / ${Math.round(data.peak_memory_mb)} MB`;

    if (data.anomaly_image) {
      els.anomalyImg.src = data.anomaly_image;
      els.anomalyImg.hidden = false;
      els.anomalyEmpty.hidden = true;
    } else {
      els.anomalyImg.hidden = true;
      els.anomalyEmpty.hidden = false;
    }

    els.downloadGcodeBtn.disabled = false;
    els.copyGcodeBtn.disabled = false;
    els.downloadJsonBtn.disabled = false;

    updateGcodeViews(data);
    if (data.model_status) syncModelStatusUI(data.model_status);
    if (state.uiMode === "simple") {
      setStatus(
        data.total_defects > 0 ? `Done: ${data.total_defects} defect(s) found` : "Done: Clean hide",
        "ok"
      );
    } else {
      setStatus(`Done (${data.preset}): ${data.total_defects} defect(s) in ${(data.total_latency_ms / 1000).toFixed(2)}s`, "ok");
    }
  }

  async function loadSamplePreview(sampleName) {
    if (!sampleName) return;
    setStatus(`Loading preview: ${sampleName}…`, "busy");
    const res = await fetch(`/api/sample-preview?sample=${encodeURIComponent(sampleName)}`);
    if (!res.ok) {
      setStatus("Failed to load sample preview", "err");
      return;
    }
    const data = await res.json();
    state.currentImageUri = data.image_uri;
    state.capturedBlob = null;
    drawCameraCanvas();
    setStatus(`Preview ready: ${sampleName} (${data.width}x${data.height})`, "ok");
  }

  async function saveCalibration(extra = {}) {
    const payload = gatherCalibrationPayload(extra);
    const res = await fetch("/api/calibration", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setStatus(`Calibration error: ${err.detail || res.status}`, "err");
      return false;
    }
    const cal = await res.json();
    syncCalibrationUI(cal);
    setStatus("Calibration saved", "ok");
    if (state.lastResult) await regenerateGcode();
    return true;
  }

  async function regenerateGcode() {
    if (!state.lastResult || !state.lastResult.job_id) return;
    const payload = {
      job_id: state.lastResult.job_id,
      gcode_settings: gatherGcodeSettings(),
      calibration_override: gatherCalibrationPayload(),
    };
    const res = await fetch("/api/gcode/regenerate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setStatus(`G-code error: ${err.detail || res.status}`, "err");
      return;
    }
    const data = await res.json();
    state.lastResult.defects = data.defects;
    state.lastResult.gcode_text = data.gcode_text;
    state.lastResult.toolpath_segments = data.toolpath_segments;
    state.lastResult.gcode_stats = data.gcode_stats;
    updateGcodeViews(data);
    setStatus("G-code regenerated for updated plotter settings", "ok");
  }

  function startPickMode(mode, text) {
    if (!state.currentImageUri) {
      setStatus("Load or capture an image first before picking points.", "err");
      return;
    }
    switchView("hud");
    state.pickMode = mode;
    state.pickPoints = [];
    els.pickText.textContent = text;
    els.pickBanner.hidden = false;
    drawCameraCanvas();
  }

  function cancelPickMode() {
    state.pickMode = null;
    state.pickPoints = [];
    els.pickBanner.hidden = true;
    drawCameraCanvas();
  }

  async function handleCanvasClick(event) {
    if (!state.pickMode || !state.currentImageWidth) return;
    const rect = els.cameraCanvas.getBoundingClientRect();
    const x = Math.round(((event.clientX - rect.left) / rect.width) * state.currentImageWidth);
    const y = Math.round(((event.clientY - rect.top) / rect.height) * state.currentImageHeight);

    if (state.pickMode === "bg") {
      const ctx = els.cameraCanvas.getContext("2d");
      const px = ctx.getImageData(x, y, 1, 1).data;
      cancelPickMode();
      await saveCalibration({ bg_color: [px[0], px[1], px[2]] });
      return;
    }

    state.pickPoints.push([x, y]);
    drawCameraCanvas();

    if (state.pickMode === "homog" && state.pickPoints.length === 4) {
      const pts = state.pickPoints.slice();
      const wMm = parseFloat(els.homogWMm.value) || 300;
      const hMm = parseFloat(els.homogHMm.value) || 200;
      cancelPickMode();
      await saveCalibration({
        homography_image_points: pts,
        homography_width_mm: wMm,
        homography_height_mm: hMm,
      });
    } else if (state.pickMode === "roi" && state.pickPoints.length === 4) {
      const pts = state.pickPoints.slice();
      cancelPickMode();
      await saveCalibration({ belt_roi_points: pts });
    }
  }

  async function runInspection() {
    const fd = new FormData();
    fd.append("preset", els.presetSelect.value);
    fd.append("hide_method", els.hideMethodSelect.value);
    fd.append("gcode_settings_json", JSON.stringify(gatherGcodeSettings()));

    if (els.rfdetrConf.value) fd.append("rfdetr_min_conf", els.rfdetrConf.value);
    if (els.dinov2Thresh.value) fd.append("dinov2_anomaly_thresh", els.dinov2Thresh.value);
    if (els.sam3Thresh.value) fd.append("sam3_threshold", els.sam3Thresh.value);
    if (els.fusionConf.value) fd.append("single_source_min_conf", els.fusionConf.value);

    if (state.sourceMode === "upload") {
      const file = els.imageFile.files[0];
      if (!file) {
        setStatus("Choose an image file to upload first.", "err");
        return;
      }
      fd.append("image", file);
    } else if (state.sourceMode === "camera") {
      if (!state.capturedBlob) {
        setStatus("Capture a stopped-belt camera frame first.", "err");
        return;
      }
      fd.append("image", state.capturedBlob, "stopped_belt_frame.png");
    } else {
      const sample = els.sampleSelect.value;
      if (!sample) {
        setStatus("Select a sample image first.", "err");
        return;
      }
      fd.append("sample_path", sample);
    }

    if (els.referenceFile.files[0]) {
      fd.append("reference_image", els.referenceFile.files[0]);
    }

    els.runInspectBtn.disabled = true;
    setStatus(
      state.uiMode === "simple"
        ? "Inspecting hide… please wait"
        : `Inspecting (${els.presetSelect.value})… please wait`,
      "busy"
    );
    try {
      const res = await fetch("/api/inspect", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        setStatus(`Inspection failed: ${err.detail || res.status}`, "err");
        return;
      }
      const data = await res.json();
      state.lastInspectSourceKey = currentSourceKey();
      renderInspectionResponse(data);
    } catch (err) {
      setStatus(`Network error: ${err.message}`, "err");
    } finally {
      els.runInspectBtn.disabled = false;
    }
  }

  function syncNestingModeUI() {
    const isSingle = els.nestingModeSelect && els.nestingModeSelect.value === "single";
    if (els.nestingPermissiveWrap) els.nestingPermissiveWrap.hidden = isSingle;
    if (els.nestingStrictLabel) {
      els.nestingStrictLabel.textContent = isSingle ? "Production Order ID" : "Strict Order ID";
    }
    if (els.runNestingBtn) {
      els.runNestingBtn.textContent = isSingle ? "Run Single Order" : "Compare Orders";
    }
  }

  function switchNestingSubView(viewKey) {
    state.nestingSubView = viewKey;
    for (const btn of els.nestingSwitchBtns) {
      btn.setAttribute("aria-pressed", String(btn.dataset.nestingView === viewKey));
    }
    const data = state.lastNesting;
    if (!data) return;
    if (viewKey === "strict" && data.strict_image) {
      els.nestingImg.src = data.strict_image;
    } else if (viewKey === "permissive" && data.permissive_image) {
      els.nestingImg.src = data.permissive_image;
    } else if (data.comparison_image) {
      els.nestingImg.src = data.comparison_image;
    }
  }

  function renderNestingComparisonUI(data) {
    state.lastNesting = data;
    const mc = data.mc_dropout || {};

    if (data.mode === "single") {
      const pl = data.plan || {};
      const prof = pl.profile || {};
      const sev = pl.severity || {};
      if (els.nestingViewSwitch) els.nestingViewSwitch.hidden = true;
      els.nestingSummary.textContent =
        `MC-Dropout N=${mc.n_passes || 0} (p=${mc.dropout_p || 0}, max var=${(mc.max_variance || 0).toFixed(4)}, OOD=${mc.ood_warning ? "YES" : "No"}) | ` +
        `${prof.order_id || ""} (${prof.grade_name || ""}): Usable=${(sev.usable_pct || 0).toFixed(1)}%, ` +
        `${pl.packed_count ?? 0} panels (${(pl.material_utilization_pct || 0).toFixed(1)}% utilization)`;

      if (data.single_image) {
        els.nestingImg.src = data.single_image;
        els.nestingImg.hidden = false;
        els.nestingEmpty.hidden = true;
      }

      const cands = pl.evaluated_candidates || [];
      els.nestingTbody.innerHTML = "";
      if (!cands.length) {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td colspan="10" class="empty-cell">No feasible placements found for ${prof.order_id || "this order"}.</td>`;
        els.nestingTbody.appendChild(tr);
        return;
      }
      for (const c of cands) {
        const tr = document.createElement("tr");
        const tot = c.total_cost === null || c.total_cost === undefined ? "INF" : Number(c.total_cost).toFixed(2);
        const cells = [
          [String(c.candidate_id || ""), ""],
          [String(c.region_note || ""), ""],
          [`[${(c.box_xyxy || []).join(", ")}] @ ${Number(c.angle_deg || 0).toFixed(0)}°`, ""],
          [Number(c.mean_variance || 0).toFixed(5), ""],
          [tot, ""],
          [Number(c.uncertainty_cost || 0).toFixed(2), ""],
          [c.compliant ? "PASS" : "SKIP", c.compliant ? "pill-ok" : "pill-warn"],
          ["—", ""],
          ["—", ""],
          ["—", ""],
        ];
        for (const [text, cls] of cells) {
          const td = document.createElement("td");
          td.textContent = text;
          if (cls) td.className = cls;
          tr.appendChild(td);
        }
        els.nestingTbody.appendChild(tr);
      }
      return;
    }

    const comp = data.comparison || {};
    const sp = comp.strict_plan || {};
    const pp = comp.permissive_plan || {};
    const sProf = sp.profile || {};
    const pProf = pp.profile || {};

    if (els.nestingViewSwitch) {
      els.nestingViewSwitch.hidden = !(data.strict_image && data.permissive_image);
    }
    if (els.nestingOnlyStrictBtn) {
      els.nestingOnlyStrictBtn.textContent = `Only ${sProf.order_id || "Strict"}`;
    }
    if (els.nestingOnlyPermBtn) {
      els.nestingOnlyPermBtn.textContent = `Only ${pProf.order_id || "Permissive"}`;
    }

    els.nestingSummary.textContent =
      `MC-Dropout N=${mc.n_passes || 0} (p=${mc.dropout_p || 0}, max var=${(mc.max_variance || 0).toFixed(4)}, OOD=${mc.ood_warning ? "YES" : "No"}) | ` +
      `${sProf.order_id || "Strict"}: ${sp.packed_count ?? 0} panels (${(sp.material_utilization_pct || 0).toFixed(1)}%) vs. ` +
      `${pProf.order_id || "Permissive"}: ${pp.packed_count ?? 0} panels (${(pp.material_utilization_pct || 0).toFixed(1)}%) | ` +
      `Shift=${(comp.center_shift_px || 0).toFixed(1)} px, Delta=${comp.panel_count_delta >= 0 ? "+" : ""}${comp.panel_count_delta ?? 0}`;

    if (data.comparison_image) {
      els.nestingImg.hidden = false;
      els.nestingEmpty.hidden = true;
      switchNestingSubView("grid");
    }

    const rows = comp.shared_candidate_table || [];
    els.nestingTbody.innerHTML = "";
    if (!rows.length) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="10" class="empty-cell">No candidate placements found inside hide.</td>`;
      els.nestingTbody.appendChild(tr);
      return;
    }

    for (const row of rows) {
      const s = row.strict || {};
      const p = row.permissive || {};
      const tr = document.createElement("tr");
      const sTot = s.total_cost === null || s.total_cost === undefined ? "INF" : Number(s.total_cost).toFixed(2);
      const pTot = p.total_cost === null || p.total_cost === undefined ? "INF" : Number(p.total_cost).toFixed(2);
      const cells = [
        [String(row.candidate_id || ""), ""],
        [String(row.label || ""), ""],
        [`[${(row.box_xyxy || []).join(", ")}] @ ${Number(row.angle_deg || 0).toFixed(0)}°`, ""],
        [Number(row.mean_variance || 0).toFixed(5), ""],
        [sTot, ""],
        [Number(s.uncertainty_cost || 0).toFixed(2), ""],
        [s.compliant ? "PASS" : "SKIP", s.compliant ? "pill-ok" : "pill-warn"],
        [pTot, ""],
        [Number(p.uncertainty_cost || 0).toFixed(2), ""],
        [p.compliant ? "PASS" : "SKIP", p.compliant ? "pill-ok" : "pill-warn"],
      ];
      for (const [text, cls] of cells) {
        const td = document.createElement("td");
        td.textContent = text;
        if (cls) td.className = cls;
        tr.appendChild(td);
      }
      els.nestingTbody.appendChild(tr);
    }
  }

  function currentSourceKey() {
    if (state.sourceMode === "upload") {
      const f = els.imageFile.files[0];
      return f ? `upload:${f.name}:${f.size}` : null;
    }
    if (state.sourceMode === "camera") {
      return state.capturedBlob ? `camera:${state.capturedBlob.size}` : null;
    }
    return els.sampleSelect.value ? `sample:${els.sampleSelect.value}` : null;
  }

  async function runNestingCompare() {
    const mode = els.nestingModeSelect ? els.nestingModeSelect.value : "compare";
    const fd = new FormData();
    fd.append("mode", mode);
    fd.append("order_id", els.nestingStrictSelect.value || "ORD-AUTO-001");
    fd.append("strict_order_id", els.nestingStrictSelect.value || "ORD-AUTO-001");
    fd.append("permissive_order_id", els.nestingPermissiveSelect.value || "ORD-FOOT-004");
    fd.append("hide_method", els.hideMethodSelect.value || "auto");
    fd.append("pattern_shape", els.nestingShapeSelect ? els.nestingShapeSelect.value : "rectangle");
    if (els.nestingAngleStep && els.nestingAngleStep.value) {
      fd.append("angle_step_deg", els.nestingAngleStep.value);
    }
    fd.append("n_passes", els.nestingPasses.value || "6");
    fd.append("dropout_p", els.nestingDropoutP.value || "0.06");

    const srcKey = currentSourceKey();
    if (state.lastResult?.job_id && srcKey && srcKey === state.lastInspectSourceKey) {
      fd.append("job_id", state.lastResult.job_id);
    }

    if (state.sourceMode === "upload") {
      const file = els.imageFile.files[0];
      if (!file) {
        setStatus("Choose an image file to upload first.", "err");
        return;
      }
      fd.append("image", file);
    } else if (state.sourceMode === "camera") {
      if (!state.capturedBlob) {
        setStatus("Capture a stopped-belt camera frame first.", "err");
        return;
      }
      fd.append("image", state.capturedBlob, "stopped_belt_frame.png");
    } else {
      const sample = els.sampleSelect.value;
      if (!sample) {
        setStatus("Select a sample image first.", "err");
        return;
      }
      fd.append("sample_path", sample);
    }

    els.runNestingBtn.disabled = true;
    setStatus(
      mode === "single"
        ? `Running MC-Dropout & Nesting for ${els.nestingStrictSelect.value}…`
        : "Running MC-Dropout & Order Nesting comparison…",
      "busy"
    );
    try {
      const res = await fetch("/api/nesting/compare", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        setStatus(`Order nesting failed: ${err.detail || res.status}`, "err");
        return;
      }
      const data = await res.json();
      renderNestingComparisonUI(data);
      if (data.model_status) syncModelStatusUI(data.model_status);
      switchView("nesting");
      setStatus(mode === "single" ? "Single-order nesting complete" : "Order nesting comparison complete", "ok");
    } catch (err) {
      setStatus(`Network error: ${err.message}`, "err");
    } finally {
      els.runNestingBtn.disabled = false;
    }
  }

  async function init() {
    let savedMode = "simple";
    try {
      const stored = window.localStorage.getItem(UI_MODE_STORAGE_KEY);
      if (stored === "advanced" || stored === "simple") savedMode = stored;
    } catch (_) {
      // Ignore storage errors
    }
    setUiMode(savedMode, { persist: false });

    const res = await fetch("/api/health");
    const info = await res.json();
    els.deviceBadge.textContent = `Device: ${info.device.toUpperCase()}`;

    state.presets = info.presets || [];
    els.presetSelect.innerHTML = "";
    for (const p of state.presets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.label;
      els.presetSelect.appendChild(opt);
    }
    const updatePresetDesc = () => {
      const match = state.presets.find((p) => p.id === els.presetSelect.value);
      els.presetDesc.textContent = match ? match.description : "";
    };
    els.presetSelect.addEventListener("change", updatePresetDesc);
    updatePresetDesc();

    els.hideMethodSelect.innerHTML = "";
    for (const h of info.hide_methods || []) {
      const opt = document.createElement("option");
      opt.value = h.id;
      opt.textContent = h.label;
      els.hideMethodSelect.appendChild(opt);
    }

    els.sampleSelect.innerHTML = "";
    for (const s of info.samples || []) {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = s;
      els.sampleSelect.appendChild(opt);
    }
    if ((info.samples || []).includes("gptALL.png")) {
      els.sampleSelect.value = "gptALL.png";
    }

    syncCalibrationUI(info.calibration);
    syncModelStatusUI(info.model_status);

    try {
      const profRes = await fetch("/api/nesting/profiles");
      if (profRes.ok) {
        const profData = await profRes.json();
        const profiles = profData.profiles || [];
        els.nestingStrictSelect.innerHTML = "";
        els.nestingPermissiveSelect.innerHTML = "";
        for (const p of profiles) {
          const label = `${p.order_id} — ${p.grade_name}`;
          const o1 = document.createElement("option");
          o1.value = p.order_id;
          o1.textContent = label;
          els.nestingStrictSelect.appendChild(o1);

          const o2 = document.createElement("option");
          o2.value = p.order_id;
          o2.textContent = label;
          els.nestingPermissiveSelect.appendChild(o2);
        }
        if (profiles.some((p) => p.order_id === "ORD-AUTO-001")) {
          els.nestingStrictSelect.value = "ORD-AUTO-001";
        }
        if (profiles.some((p) => p.order_id === "ORD-FOOT-004")) {
          els.nestingPermissiveSelect.value = "ORD-FOOT-004";
        }
        const shapes = profData.pattern_shapes || [];
        if (els.nestingShapeSelect && shapes.length) {
          els.nestingShapeSelect.innerHTML = "";
          for (const s of shapes) {
            const opt = document.createElement("option");
            opt.value = s.key;
            opt.textContent = s.label;
            els.nestingShapeSelect.appendChild(opt);
          }
        }
      }
    } catch (_) {
      // Non-fatal if profiles endpoint is unavailable
    }

    drawCameraCanvas();
    drawPlotterBed();
    if (els.sampleSelect.value) {
      await loadSamplePreview(els.sampleSelect.value);
    }
  }

  function bindTabKeyboard(tabs, onSelect) {
    tabs.forEach((tab, idx) => {
      tab.addEventListener("keydown", (e) => {
        let nextIdx = null;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = tabs.length - 1;
        if (nextIdx !== null) {
          e.preventDefault();
          tabs[nextIdx].focus();
          onSelect(tabs[nextIdx]);
        }
      });
    });
  }

  // Event listeners
  els.modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => setUiMode(btn.dataset.uiModeBtn));
  });

  els.sourceTabs.forEach((tab) => {
    tab.addEventListener("click", () => switchSourceMode(tab.dataset.sourceMode));
  });
  bindTabKeyboard(els.sourceTabs, (t) => switchSourceMode(t.dataset.sourceMode));

  els.viewTabs.forEach((tab) => {
    tab.addEventListener("click", () => switchView(tab.dataset.view));
  });
  bindTabKeyboard(els.viewTabs, (t) => switchView(t.dataset.view));
  els.loadSampleBtn.addEventListener("click", () => loadSamplePreview(els.sampleSelect.value));
  els.sampleSelect.addEventListener("change", () => loadSamplePreview(els.sampleSelect.value));

  els.imageFile.addEventListener("change", () => {
    const file = els.imageFile.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      state.currentImageUri = reader.result;
      state.capturedBlob = null;
      drawCameraCanvas();
      setStatus(`Loaded ${file.name}`, "ok");
    };
    reader.readAsDataURL(file);
  });

  els.startWebcamBtn.addEventListener("click", async () => {
    try {
      state.webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
      els.webcamVideo.srcObject = state.webcamStream;
      els.cameraHint.textContent = "Live camera active. Stop belt, then click Capture Frame.";
    } catch (err) {
      setStatus(`Browser webcam unavailable: ${err.message}`, "err");
    }
  });

  els.captureWebcamBtn.addEventListener("click", () => {
    const video = els.webcamVideo;
    if (!video.videoWidth) {
      setStatus("Start the browser webcam before capturing.", "err");
      return;
    }
    const off = document.createElement("canvas");
    off.width = video.videoWidth;
    off.height = video.videoHeight;
    off.getContext("2d").drawImage(video, 0, 0);
    state.currentImageUri = off.toDataURL("image/png");
    off.toBlob((blob) => {
      state.capturedBlob = blob;
      drawCameraCanvas();
      setStatus(`Captured ${off.width}x${off.height} stopped-belt frame`, "ok");
    }, "image/png");
  });

  els.grabCvCamBtn.addEventListener("click", async () => {
    const fd = new FormData();
    fd.append("source", els.cvCamIndex.value || "0");
    setStatus("Grabbing OpenCV camera snapshot…", "busy");
    const res = await fetch("/api/camera/snapshot", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setStatus(err.detail || "Camera capture failed", "err");
      return;
    }
    const data = await res.json();
    state.currentImageUri = data.image_uri;
    const blobRes = await fetch(data.image_uri);
    state.capturedBlob = await blobRes.blob();
    drawCameraCanvas();
    setStatus(`Grabbed USB cam frame (${data.width}x${data.height})`, "ok");
  });

  els.inspectForm.addEventListener("submit", (e) => {
    e.preventDefault();
    runInspection();
  });

  els.calForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!els.calForm.checkValidity()) {
      els.calForm.reportValidity();
      return;
    }
    await saveCalibration();
  });

  els.resetCalBtn.addEventListener("click", async () => {
    const res = await fetch("/api/calibration/reset", { method: "POST" });
    if (res.ok) {
      syncCalibrationUI(await res.json());
      setStatus("Calibration reset to defaults", "ok");
      if (state.lastResult) await regenerateGcode();
    }
  });

  els.pickHomogBtn.addEventListener("click", () => {
    startPickMode("homog", "Click 4 corners clockwise (Top-Left -> Top-Right -> Bottom-Right -> Bottom-Left) on the calibration target.");
  });
  els.clearHomogBtn.addEventListener("click", () => saveCalibration({ clear_homography: true }));
  els.pickRoiBtn.addEventListener("click", () => {
    startPickMode("roi", "Click 4 corners around the conveyor belt area.");
  });
  els.pickBgBtn.addEventListener("click", () => {
    startPickMode("bg", "Click directly on the empty conveyor belt surface to sample its color.");
  });
  els.cancelPickBtn.addEventListener("click", cancelPickMode);
  els.cameraCanvas.addEventListener("click", handleCanvasClick);

  els.emptyBeltFile.addEventListener("change", async () => {
    const file = els.emptyBeltFile.files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("image", file);
    const res = await fetch("/api/calibration/empty-belt", { method: "POST", body: fd });
    if (res.ok) {
      syncCalibrationUI(await res.json());
      setStatus("Empty-belt reference image saved", "ok");
    }
  });

  els.regenGcodeBtn.addEventListener("click", regenerateGcode);
  els.gcodeForm.addEventListener("change", () => {
    if (state.lastResult) regenerateGcode();
  });

  els.downloadGcodeBtn.addEventListener("click", () => {
    if (state.lastResult?.job_id) {
      window.location.href = `/api/jobs/${state.lastResult.job_id}/export.gcode`;
    }
  });
  els.downloadJsonBtn.addEventListener("click", () => {
    if (state.lastResult?.job_id) {
      window.location.href = `/api/jobs/${state.lastResult.job_id}/targets.json`;
    }
  });
  els.copyGcodeBtn.addEventListener("click", async () => {
    if (!els.gcodeOutput.value) return;
    await navigator.clipboard.writeText(els.gcodeOutput.value);
    setStatus("G-code copied to clipboard", "ok");
  });

  els.unloadModelsBtn.addEventListener("click", async () => {
    els.unloadModelsBtn.disabled = true;
    setStatus("Unloading models from memory…", "busy");
    try {
      const res = await fetch("/api/models/unload", { method: "POST" });
      if (!res.ok) {
        setStatus(`Unload failed (${res.status})`, "err");
        return;
      }
      const ms = await res.json();
      syncModelStatusUI(ms);
      setStatus(`Models unloaded (${Math.round(ms.rss_mb || 0)} MB RSS)`, "ok");
    } catch (err) {
      setStatus(`Unload error: ${err.message}`, "err");
    }
  });

  if (els.runNestingBtn) {
    els.runNestingBtn.addEventListener("click", runNestingCompare);
  }
  if (els.nestingModeSelect) {
    els.nestingModeSelect.addEventListener("change", syncNestingModeUI);
    syncNestingModeUI();
  }
  for (const btn of els.nestingSwitchBtns) {
    btn.addEventListener("click", () => switchNestingSubView(btn.dataset.nestingView));
  }

  init().catch((err) => setStatus(`Init error: ${err.message}`, "err"));
})();
