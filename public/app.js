(() => {
  const SIZE = 256;
  const TOTAL_PX = SIZE * SIZE;
  const MODEL_GZ_URL = "/model/unet_int8.onnx.gz";
  const MODEL_CACHE_NAME = "neuroseg-model-v1";
  const MODEL_CACHE_KEY = "/model/unet_int8.onnx.raw";

  const HEATMAP_ANCHORS = [
    [0.0, 30, 64, 175],
    [0.25, 14, 116, 144],
    [0.5, 245, 158, 11],
    [0.75, 234, 88, 12],
    [1.0, 185, 28, 28],
  ];

  function buildHeatmapLut() {
    const lut = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const p = i / 255;
      let seg = 0;
      while (seg < HEATMAP_ANCHORS.length - 2 && p > HEATMAP_ANCHORS[seg + 1][0]) {
        seg++;
      }
      const a0 = HEATMAP_ANCHORS[seg];
      const a1 = HEATMAP_ANCHORS[seg + 1];
      const t = (p - a0[0]) / Math.max(1e-6, a1[0] - a0[0]);
      lut[i * 3] = Math.round(a0[1] + t * (a1[1] - a0[1]));
      lut[i * 3 + 1] = Math.round(a0[2] + t * (a1[2] - a0[2]));
      lut[i * 3 + 2] = Math.round(a0[3] + t * (a1[3] - a0[3]));
    }
    return lut;
  }

  const HEATMAP_LUT = buildHeatmapLut();

  const state = {
    session: null,
    sessionPromise: null,
    sliceFile: null,
    sampleUrl: null,
    sampleName: null,
    maskFile: null,
    isRunning: false,
    cached: null, // { rgb: Uint8ClampedArray, probs: Float32Array, trueMask: Uint8Array | null }
  };

  const els = {
    modelReadyBadge: document.getElementById("modelReadyBadge"),
    sliceInput: document.getElementById("sliceInput"),
    sliceDropzone: document.getElementById("sliceDropzone"),
    sliceDropLabel: document.getElementById("sliceDropLabel"),
    samplesBlock: document.getElementById("samplesBlock"),
    sampleList: document.getElementById("sampleList"),
    maskInput: document.getElementById("maskInput"),
    maskLabel: document.getElementById("maskLabel"),
    clearMaskBtn: document.getElementById("clearMaskBtn"),
    clearAllBtn: document.getElementById("clearAllBtn"),
    thresholdSlider: document.getElementById("thresholdSlider"),
    thresholdValue: document.getElementById("thresholdValue"),
    opacitySlider: document.getElementById("opacitySlider"),
    opacityValue: document.getElementById("opacityValue"),
    analyzeBtn: document.getElementById("analyzeBtn"),
    statusChip: document.getElementById("statusChip"),
    errorBanner: document.getElementById("errorBanner"),
    downloadActions: document.getElementById("downloadActions"),
    downloadOverlay: document.getElementById("downloadOverlay"),
    downloadHeatmap: document.getElementById("downloadHeatmap"),
    imgOriginal: document.getElementById("imgOriginal"),
    imgOverlay: document.getElementById("imgOverlay"),
    imgHeatmap: document.getElementById("imgHeatmap"),
    phOriginal: document.getElementById("phOriginal"),
    phOverlay: document.getElementById("phOverlay"),
    phHeatmap: document.getElementById("phHeatmap"),
    contourLegend: document.getElementById("contourLegend"),
    metricAreaPx: document.getElementById("metricAreaPx"),
    metricAreaPct: document.getElementById("metricAreaPct"),
    metricConfidence: document.getElementById("metricConfidence"),
    metricConfidenceSub: document.getElementById("metricConfidenceSub"),
    metricUncertain: document.getElementById("metricUncertain"),
    gtMetricsRow: document.getElementById("gtMetricsRow"),
    metricDice: document.getElementById("metricDice"),
    metricDiceSub: document.getElementById("metricDiceSub"),
    metricIoU: document.getElementById("metricIoU"),
    metricIoUSub: document.getElementById("metricIoUSub"),
    benchMeanDice: document.getElementById("benchMeanDice"),
    benchMedianDice: document.getElementById("benchMedianDice"),
    benchFalseAlarm: document.getElementById("benchFalseAlarm"),
    benchFalseAlarmSub: document.getElementById("benchFalseAlarmSub"),
    togglePatientsBtn: document.getElementById("togglePatientsBtn"),
    patientDrawer: document.getElementById("patientDrawer"),
    patientTable: document.getElementById("patientTable"),
    heroScanPill: document.getElementById("heroScanPill"),
    heroScanPillText: document.getElementById("heroScanPillText"),
    heroGlassTitle: document.getElementById("heroGlassTitle"),
    heroGlassPrimary: document.getElementById("heroGlassPrimary"),
    heroGlassSub: document.getElementById("heroGlassSub"),
    heatmapFrame: document.getElementById("heatmapFrame"),
    heatmapReadout: document.getElementById("heatmapReadout"),
    scaleThresholdMarker: document.getElementById("scaleThresholdMarker"),
    scaleCenterLabel: document.getElementById("scaleCenterLabel"),
  };

  function setModelBadge(status, text) {
    els.modelReadyBadge.className = `badge ${status === "ready" ? "badge-live" : "badge-disclaimer"}`;
    els.modelReadyBadge.innerHTML =
      status === "ready"
        ? `<span class="dot"></span>${text}`
        : text;
  }

  async function fetchModelBytes() {
    // 1. Fast path: load already-decompressed weights from browser Cache API
    if ("caches" in window) {
      try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        const hit = await cache.match(MODEL_CACHE_KEY);
        if (hit) {
          setModelBadge("loading", "Initializing cached AI model...");
          return new Uint8Array(await hit.arrayBuffer());
        }
      } catch {
        // Ignore storage errors (e.g. private mode)
      }
    }

    // 2. Network path: stream gzipped model (~15.6 MB) with live % progress
    setModelBadge("loading", "Downloading AI model (0%)...");
    const resp = await fetch(MODEL_GZ_URL);
    if (!resp.ok) {
      throw new Error(`Model download failed (${resp.status}).`);
    }

    const totalBytes = Number(resp.headers.get("Content-Length")) || 16360000;
    let loadedBytes = 0;

    let gzBlob;
    if (resp.body && typeof resp.body.getReader === "function") {
      const reader = resp.body.getReader();
      const chunks = [];
      let lastPct = -1;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loadedBytes += value.byteLength;
        const pct = Math.min(99, Math.round((loadedBytes / totalBytes) * 100));
        if (pct !== lastPct) {
          lastPct = pct;
          setModelBadge("loading", `Downloading AI model (${pct}%)...`);
        }
      }
      gzBlob = new Blob(chunks);
    } else {
      gzBlob = await resp.blob();
    }

    setModelBadge("loading", "Preparing AI model...");
    let rawBuf;
    if (typeof DecompressionStream !== "undefined") {
      const ds = new DecompressionStream("gzip");
      const decompressedStream = gzBlob.stream().pipeThrough(ds);
      rawBuf = await new Response(decompressedStream).arrayBuffer();
    } else {
      rawBuf = await gzBlob.arrayBuffer();
    }

    // Save decompressed bytes to Cache API for instant repeat loads
    if ("caches" in window) {
      caches
        .open(MODEL_CACHE_NAME)
        .then((cache) =>
          cache.put(
            MODEL_CACHE_KEY,
            new Response(rawBuf, { headers: { "Content-Type": "application/octet-stream" } })
          )
        )
        .catch(() => {});
    }

    return new Uint8Array(rawBuf);
  }

  async function ensureSession() {
    if (state.session) return state.session;
    if (!state.sessionPromise) {
      state.sessionPromise = (async () => {
        if (typeof ort === "undefined") {
          throw new Error("ONNX Runtime Web failed to load.");
        }
        ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
        ort.env.wasm.numThreads = 1;
        const modelBytes = await fetchModelBytes();
        setModelBadge("loading", "Starting inference engine...");
        const sess = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["wasm"],
        });
        state.session = sess;
        setModelBadge("ready", "Live Model Ready");
        return sess;
      })().catch((err) => {
        state.sessionPromise = null;
        setModelBadge("error", "Model load failed");
        throw err;
      });
    }
    return state.sessionPromise;
  }

  function hasScanSelected() {
    return Boolean(state.sliceFile || state.sampleUrl);
  }

  function syncControls() {
    const ready = hasScanSelected();
    els.analyzeBtn.disabled = !ready || state.isRunning;
    els.analyzeBtn.textContent = state.isRunning ? "Analyzing slice..." : "Run segmentation";
    els.clearAllBtn.hidden = !ready && !state.maskFile;
    els.clearMaskBtn.hidden = !state.maskFile;
  }

  function setError(message) {
    if (!message) {
      els.errorBanner.hidden = true;
      els.errorBanner.textContent = "";
      return;
    }
    els.errorBanner.textContent = message;
    els.errorBanner.hidden = false;
  }

  function setViewportImage(imgEl, phEl, dataUrl) {
    if (dataUrl) {
      imgEl.src = dataUrl;
      imgEl.hidden = false;
      phEl.hidden = true;
    } else {
      imgEl.removeAttribute("src");
      imgEl.hidden = true;
      phEl.hidden = false;
    }
  }

  function rgbaToSizedRgb(rgba, srcWidth, srcHeight, nearest = false) {
    const srcCanvas = document.createElement("canvas");
    srcCanvas.width = srcWidth;
    srcCanvas.height = srcHeight;
    const srcCtx = srcCanvas.getContext("2d");
    const srcData = new ImageData(new Uint8ClampedArray(rgba), srcWidth, srcHeight);
    srcCtx.putImageData(srcData, 0, 0);

    const dstCanvas = document.createElement("canvas");
    dstCanvas.width = SIZE;
    dstCanvas.height = SIZE;
    const dstCtx = dstCanvas.getContext("2d", { willReadFrequently: true });
    dstCtx.imageSmoothingEnabled = !nearest;
    dstCtx.drawImage(srcCanvas, 0, 0, SIZE, SIZE);

    const sizedRgba = dstCtx.getImageData(0, 0, SIZE, SIZE).data;
    const rgb = new Uint8ClampedArray(TOTAL_PX * 3);
    for (let i = 0, j = 0; i < TOTAL_PX; i++, j += 4) {
      rgb[i * 3] = sizedRgba[j];
      rgb[i * 3 + 1] = sizedRgba[j + 1];
      rgb[i * 3 + 2] = sizedRgba[j + 2];
    }
    return rgb;
  }

  function isTiffHeader(bytes, name = "") {
    if (/\.tiff?$/i.test(name)) return true;
    if (bytes.length < 4) return false;
    return (
      (bytes[0] === 0x49 && bytes[1] === 0x49 && bytes[2] === 0x2a && bytes[3] === 0x00) ||
      (bytes[0] === 0x4d && bytes[1] === 0x4d && bytes[2] === 0x00 && bytes[3] === 0x2a)
    );
  }

  async function decodeTiffBuffer(buf, nearest = false) {
    if (typeof UTIF === "undefined") {
      throw new Error("TIFF decoder failed to load.");
    }
    const ifds = UTIF.decode(buf);
    if (!ifds || ifds.length === 0) {
      throw new Error("Could not decode TIFF image.");
    }
    UTIF.decodeImage(buf, ifds[0]);
    const rgba = UTIF.toRGBA8(ifds[0]);
    return rgbaToSizedRgb(rgba, ifds[0].width, ifds[0].height, nearest);
  }

  function decodeStandardImage(source, nearest = false) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      let objectUrl = null;
      img.onload = () => {
        try {
          const canvas = document.createElement("canvas");
          canvas.width = SIZE;
          canvas.height = SIZE;
          const ctx = canvas.getContext("2d", { willReadFrequently: true });
          ctx.imageSmoothingEnabled = !nearest;
          ctx.drawImage(img, 0, 0, SIZE, SIZE);
          const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;
          const rgb = new Uint8ClampedArray(TOTAL_PX * 3);
          for (let i = 0, j = 0; i < TOTAL_PX; i++, j += 4) {
            rgb[i * 3] = rgba[j];
            rgb[i * 3 + 1] = rgba[j + 1];
            rgb[i * 3 + 2] = rgba[j + 2];
          }
          resolve(rgb);
        } catch (err) {
          reject(err);
        } finally {
          if (objectUrl) URL.revokeObjectURL(objectUrl);
        }
      };
      img.onerror = () => {
        if (objectUrl) URL.revokeObjectURL(objectUrl);
        reject(new Error("Could not decode image file. Use PNG, JPG, WEBP, or TIFF."));
      };
      if (source instanceof File) {
        objectUrl = URL.createObjectURL(source);
        img.src = objectUrl;
      } else {
        img.crossOrigin = "anonymous";
        img.src = source;
      }
    });
  }

  async function loadSourceToRgb(source, nearest = false) {
    if (source instanceof File) {
      const buf = await source.arrayBuffer();
      const head = new Uint8Array(buf, 0, Math.min(4, buf.byteLength));
      if (isTiffHeader(head, source.name)) {
        return decodeTiffBuffer(buf, nearest);
      }
      try {
        return await decodeStandardImage(source, nearest);
      } catch {
        if (typeof createImageBitmap === "function") {
          const bmp = await createImageBitmap(source);
          const canvas = document.createElement("canvas");
          canvas.width = SIZE;
          canvas.height = SIZE;
          const ctx = canvas.getContext("2d", { willReadFrequently: true });
          ctx.imageSmoothingEnabled = !nearest;
          ctx.drawImage(bmp, 0, 0, SIZE, SIZE);
          bmp.close();
          const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;
          const rgb = new Uint8ClampedArray(TOTAL_PX * 3);
          for (let i = 0, j = 0; i < TOTAL_PX; i++, j += 4) {
            rgb[i * 3] = rgba[j];
            rgb[i * 3 + 1] = rgba[j + 1];
            rgb[i * 3 + 2] = rgba[j + 2];
          }
          return rgb;
        }
        throw new Error("Could not decode image file. Use PNG, JPG, WEBP, or TIFF.");
      }
    }
    return decodeStandardImage(source, nearest);
  }

  async function decodeTrueMask(file) {
    const rgb = await loadSourceToRgb(file, true);
    let maxVal = 0;
    const gray = new Uint8Array(TOTAL_PX);
    for (let i = 0; i < TOTAL_PX; i++) {
      const g = Math.round(0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2]);
      gray[i] = g;
      if (g > maxVal) maxVal = g;
    }
    const cutoff = maxVal > 1 ? 127 : 0;
    const mask = new Uint8Array(TOTAL_PX);
    for (let i = 0; i < TOTAL_PX; i++) {
      mask[i] = gray[i] > cutoff ? 1 : 0;
    }
    return mask;
  }

  async function predictProbabilities(rgb) {
    // Per-slice brain-pixel normalization matching training & PyTorch inference
    const sum = [0, 0, 0];
    let count = 0;
    for (let i = 0; i < TOTAL_PX; i++) {
      const r = rgb[i * 3];
      const g = rgb[i * 3 + 1];
      const b = rgb[i * 3 + 2];
      if (r + g + b > 0) {
        sum[0] += r;
        sum[1] += g;
        sum[2] += b;
        count++;
      }
    }

    const mu = count > 0 ? [sum[0] / count, sum[1] / count, sum[2] / count] : [0, 0, 0];
    const sq = [0, 0, 0];
    if (count > 0) {
      for (let i = 0; i < TOTAL_PX; i++) {
        const r = rgb[i * 3];
        const g = rgb[i * 3 + 1];
        const b = rgb[i * 3 + 2];
        if (r + g + b > 0) {
          sq[0] += (r - mu[0]) ** 2;
          sq[1] += (g - mu[1]) ** 2;
          sq[2] += (b - mu[2]) ** 2;
        }
      }
    }
    const sd =
      count > 0
        ? [Math.sqrt(sq[0] / count) + 1e-6, Math.sqrt(sq[1] / count) + 1e-6, Math.sqrt(sq[2] / count) + 1e-6]
        : [1, 1, 1];

    const inputData = new Float32Array(3 * TOTAL_PX);
    for (let i = 0; i < TOTAL_PX; i++) {
      inputData[i] = (rgb[i * 3] - mu[0]) / sd[0];
      inputData[TOTAL_PX + i] = (rgb[i * 3 + 1] - mu[1]) / sd[1];
      inputData[2 * TOTAL_PX + i] = (rgb[i * 3 + 2] - mu[2]) / sd[2];
    }

    const session = await ensureSession();
    const tensor = new ort.Tensor("float32", inputData, [1, 3, SIZE, SIZE]);
    const outputs = await session.run({ input: tensor });
    const logits = outputs.logits.data;
    const probs = new Float32Array(TOTAL_PX);
    for (let i = 0; i < TOTAL_PX; i++) {
      probs[i] = 1 / (1 + Math.exp(-logits[i]));
    }
    return probs;
  }

  function rgbToDataUrl(rgbBytes) {
    const canvas = document.createElement("canvas");
    canvas.width = SIZE;
    canvas.height = SIZE;
    const ctx = canvas.getContext("2d");
    const imgData = ctx.createImageData(SIZE, SIZE);
    const dst = imgData.data;
    for (let i = 0; i < TOTAL_PX; i++) {
      dst[i * 4] = rgbBytes[i * 3];
      dst[i * 4 + 1] = rgbBytes[i * 3 + 1];
      dst[i * 4 + 2] = rgbBytes[i * 3 + 2];
      dst[i * 4 + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
    return canvas.toDataURL("image/png");
  }

  function isContourPixel(mask, idx) {
    if (!mask[idx]) return false;
    const x = idx % SIZE;
    const y = (idx / SIZE) | 0;
    if (x === 0 || x === SIZE - 1 || y === 0 || y === SIZE - 1) return true;
    return !mask[idx - 1] || !mask[idx + 1] || !mask[idx - SIZE] || !mask[idx + SIZE];
  }

  function renderFromCached() {
    if (!state.cached) return;
    const { rgb, probs, trueMask } = state.cached;
    const threshold = Number(els.thresholdSlider.value);
    const opacity = Number(els.opacitySlider.value);

    const predMask = new Uint8Array(TOTAL_PX);
    let areaPx = 0;
    let probSum = 0;
    let maxProb = 0;
    let uncertainPx = 0;

    for (let i = 0; i < TOTAL_PX; i++) {
      const p = probs[i];
      if (p > maxProb) maxProb = p;
      if (p >= 0.25 && p <= 0.75) uncertainPx++;
      if (p > threshold) {
        predMask[i] = 1;
        areaPx++;
        probSum += p;
      }
    }

    // Build overlay image
    const overlayRgb = new Uint8ClampedArray(rgb);
    for (let i = 0; i < TOTAL_PX; i++) {
      if (predMask[i]) {
        overlayRgb[i * 3] = Math.round((1 - opacity) * rgb[i * 3] + opacity * 220);
        overlayRgb[i * 3 + 1] = Math.round((1 - opacity) * rgb[i * 3 + 1] + opacity * 38);
        overlayRgb[i * 3 + 2] = Math.round((1 - opacity) * rgb[i * 3 + 2] + opacity * 38);
      }
    }
    for (let i = 0; i < TOTAL_PX; i++) {
      if (isContourPixel(predMask, i)) {
        overlayRgb[i * 3] = 239;
        overlayRgb[i * 3 + 1] = 68;
        overlayRgb[i * 3 + 2] = 68;
      }
      if (trueMask && isContourPixel(trueMask, i)) {
        overlayRgb[i * 3] = 16;
        overlayRgb[i * 3 + 1] = 185;
        overlayRgb[i * 3 + 2] = 129;
      }
    }

    // Build probability heatmap blended over grayscale MRI anatomy
    const heatmapRgb = new Uint8ClampedArray(TOTAL_PX * 3);
    for (let i = 0; i < TOTAL_PX; i++) {
      const gray = 0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2];
      const p = probs[i];
      // Boost mid/low probabilities visually so uncertain margins stand out cleanly
      const colorPos = Math.pow(p, 0.72);
      const lutIdx = Math.min(255, Math.max(0, Math.round(colorPos * 255))) * 3;
      const isBrain = gray > 14;
      const alpha = isBrain
        ? Math.min(0.86, 0.28 + 0.58 * Math.pow(p, 0.55))
        : Math.min(0.86, Math.max(0, (p - 0.02) / 0.25));
      heatmapRgb[i * 3] = Math.round((1 - alpha) * gray + alpha * HEATMAP_LUT[lutIdx]);
      heatmapRgb[i * 3 + 1] = Math.round((1 - alpha) * gray + alpha * HEATMAP_LUT[lutIdx + 1]);
      heatmapRgb[i * 3 + 2] = Math.round((1 - alpha) * gray + alpha * HEATMAP_LUT[lutIdx + 2]);
    }
    // Highlight the active decision-threshold contour subtly in amber-white on the heatmap
    for (let i = 0; i < TOTAL_PX; i++) {
      if (isContourPixel(predMask, i)) {
        heatmapRgb[i * 3] = Math.round(0.35 * heatmapRgb[i * 3] + 0.65 * 253);
        heatmapRgb[i * 3 + 1] = Math.round(0.35 * heatmapRgb[i * 3 + 1] + 0.65 * 224);
        heatmapRgb[i * 3 + 2] = Math.round(0.35 * heatmapRgb[i * 3 + 2] + 0.65 * 71);
      }
    }

    const originalUrl = rgbToDataUrl(rgb);
    const overlayUrl = rgbToDataUrl(overlayRgb);
    const heatmapUrl = rgbToDataUrl(heatmapRgb);

    setError("");
    if (areaPx > 0) {
      els.statusChip.className = "status-chip status-detected";
      els.statusChip.textContent = "Tumor detected";
      if (els.heroScanPill) {
        els.heroScanPill.className = "float-pill detected";
        els.heroScanPillText.textContent = "Tumor detected";
      }
    } else {
      els.statusChip.className = "status-chip status-clear";
      els.statusChip.textContent = "No tumor detected";
      if (els.heroScanPill) {
        els.heroScanPill.className = "float-pill clear";
        els.heroScanPillText.textContent = "No tumor detected";
      }
    }

    setViewportImage(els.imgOriginal, els.phOriginal, originalUrl);
    setViewportImage(els.imgOverlay, els.phOverlay, overlayUrl);
    setViewportImage(els.imgHeatmap, els.phHeatmap, heatmapUrl);

    els.downloadOverlay.href = overlayUrl;
    els.downloadHeatmap.href = heatmapUrl;
    els.downloadActions.hidden = false;
    els.contourLegend.hidden = !trueMask;

    const areaPct = (areaPx / TOTAL_PX) * 100;
    els.metricAreaPx.classList.remove("muted");
    els.metricAreaPx.textContent = `${areaPx.toLocaleString()} px`;
    els.metricAreaPct.textContent = `${areaPct.toFixed(2)}% of ${TOTAL_PX.toLocaleString()} px slice`;

    if (areaPx > 0) {
      const meanConf = probSum / areaPx;
      els.metricConfidence.classList.remove("muted");
      els.metricConfidence.textContent = `${(meanConf * 100).toFixed(1)}%`;
      els.metricConfidenceSub.textContent = `Mean prob. inside tumor (max ${(maxProb * 100).toFixed(1)}%)`;
      if (els.heroGlassTitle) {
        els.heroGlassTitle.textContent = "Active Slice";
        els.heroGlassPrimary.textContent = `${areaPx.toLocaleString()} px (${areaPct.toFixed(2)}%)`;
        els.heroGlassSub.textContent = `${(meanConf * 100).toFixed(1)}% avg. confidence`;
      }
    } else {
      els.metricConfidence.textContent = "N/A";
      els.metricConfidence.classList.add("muted");
      els.metricConfidenceSub.textContent = `No predicted tumor (max prob. ${(maxProb * 100).toFixed(1)}%)`;
      if (els.heroGlassTitle) {
        els.heroGlassTitle.textContent = "Active Slice";
        els.heroGlassPrimary.textContent = "0 px (0.00%)";
        els.heroGlassSub.textContent = `Max prob. ${(maxProb * 100).toFixed(1)}%`;
      }
    }

    els.metricUncertain.classList.remove("muted");
    els.metricUncertain.textContent = `${uncertainPx.toLocaleString()} px`;

    if (trueMask) {
      let trueSum = 0;
      let intersection = 0;
      let union = 0;
      for (let i = 0; i < TOTAL_PX; i++) {
        const p = predMask[i];
        const t = trueMask[i];
        if (t) trueSum++;
        if (p && t) intersection++;
        if (p || t) union++;
      }
      const dice = areaPx + trueSum === 0 ? 1 : (2 * intersection) / (areaPx + trueSum);
      const iou = areaPx + trueSum === 0 ? 1 : union > 0 ? intersection / union : 0;

      els.gtMetricsRow.hidden = false;
      els.metricDice.textContent = dice.toFixed(3);
      els.metricDiceSub.textContent = `True mask: ${trueSum.toLocaleString()} px`;
      els.metricIoU.textContent = iou.toFixed(3);
      els.metricIoUSub.textContent = `Overlap: ${intersection.toLocaleString()} px`;
    } else {
      els.gtMetricsRow.hidden = true;
    }
  }

  function resetResults() {
    state.cached = null;
    setError("");
    els.statusChip.className = "status-chip status-idle";
    els.statusChip.textContent = "Awaiting scan";
    els.downloadActions.hidden = true;
    els.contourLegend.hidden = true;
    els.gtMetricsRow.hidden = true;
    if (els.heatmapReadout) els.heatmapReadout.hidden = true;

    setViewportImage(els.imgOriginal, els.phOriginal, null);
    setViewportImage(els.imgOverlay, els.phOverlay, null);
    setViewportImage(els.imgHeatmap, els.phHeatmap, null);

    els.metricAreaPx.textContent = "—";
    els.metricAreaPx.classList.add("muted");
    els.metricAreaPct.textContent = "Upload a slice to measure";

    els.metricConfidence.textContent = "—";
    els.metricConfidence.classList.add("muted");
    els.metricConfidenceSub.textContent = "Avg. probability inside tumor";

    els.metricUncertain.textContent = "—";
    els.metricUncertain.classList.add("muted");
    if (els.heroScanPill) {
      els.heroScanPill.className = "float-pill";
      els.heroScanPillText.textContent = "Brain MRI · 256×256";
      els.heroGlassTitle.textContent = "22 Unseen Patients";
      els.heroGlassPrimary.textContent = "Mean Dice 0.858";
      els.heroGlassSub.textContent = "Upload or select a slice →";
    }
  }

  async function runAnalysis() {
    if (!hasScanSelected() || state.isRunning) return;
    state.isRunning = true;
    syncControls();
    setError("");

    try {
      const source = state.sliceFile || state.sampleUrl;
      const [rgb, trueMask] = await Promise.all([
        loadSourceToRgb(source),
        state.maskFile ? decodeTrueMask(state.maskFile) : Promise.resolve(null),
      ]);
      const probs = await predictProbabilities(rgb);
      state.cached = { rgb, probs, trueMask };
      renderFromCached();
    } catch (err) {
      setError(err.message || "Unable to analyze MRI slice.");
    } finally {
      state.isRunning = false;
      syncControls();
    }
  }

  function highlightActiveSample(filename) {
    for (const btn of els.sampleList.querySelectorAll(".sample-pill")) {
      btn.classList.toggle("active", btn.dataset.filename === filename);
    }
  }

  function selectSliceFile(file) {
    if (!file) return;
    state.sliceFile = file;
    state.sampleUrl = null;
    state.sampleName = null;
    els.sliceDropLabel.textContent = file.name;
    highlightActiveSample(null);
    syncControls();
    runAnalysis();
  }

  function selectSample(sample) {
    state.sampleUrl = sample.url;
    state.sampleName = sample.filename;
    state.sliceFile = null;
    els.sliceInput.value = "";
    els.sliceDropLabel.textContent = `Sample: ${sample.label}`;
    highlightActiveSample(sample.filename);
    syncControls();
    runAnalysis();
  }

  const FALLBACK_INFO = {
    samples: [
      { filename: "TCGA_CS_6665_20010817.png", label: "TCGA CS 6665 20010817", url: "/samples/TCGA_CS_6665_20010817.png" },
      { filename: "TCGA_DU_5852_19950709.png", label: "TCGA DU 5852 19950709", url: "/samples/TCGA_DU_5852_19950709.png" },
      { filename: "TCGA_HT_7616_19940813.png", label: "TCGA HT 7616 19940813", url: "/samples/TCGA_HT_7616_19940813.png" },
    ],
    benchmark: {
      summary: {
        baseline_mean_dice: 0.147,
        baseline_false_alarm_slices: 454,
        baseline_false_alarm_rate_pct: 94.0,
        unet_mean_dice: 0.858,
        unet_median_dice: 0.889,
        unet_false_alarm_slices: 11,
        tumor_free_slices: 483,
        unet_false_alarm_rate_pct: 2.28,
        cohort_patients: 22,
      },
      per_patient: [
        { patient_id: "TCGA_DU_5852_19950709", baseline_dice: 0.001, unet_dice: 0.496 },
        { patient_id: "TCGA_CS_6665_20010817", baseline_dice: 0.242, unet_dice: 0.634 },
        { patient_id: "TCGA_HT_7616_19940813", baseline_dice: 0.241, unet_dice: 0.783 },
        { patient_id: "TCGA_FG_6692_20020606", baseline_dice: 0.076, unet_dice: 0.794 },
        { patient_id: "TCGA_HT_7602_19951103", baseline_dice: 0.272, unet_dice: 0.808 },
        { patient_id: "TCGA_FG_8189_20030516", baseline_dice: 0.015, unet_dice: 0.82 },
        { patient_id: "TCGA_HT_7608_19940304", baseline_dice: 0.023, unet_dice: 0.826 },
        { patient_id: "TCGA_FG_6688_20020215", baseline_dice: 0.206, unet_dice: 0.866 },
        { patient_id: "TCGA_CS_5393_19990606", baseline_dice: 0.417, unet_dice: 0.869 },
        { patient_id: "TCGA_CS_4941_19960909", baseline_dice: 0.179, unet_dice: 0.872 },
        { patient_id: "TCGA_DU_7018_19911220", baseline_dice: 0.023, unet_dice: 0.887 },
        { patient_id: "TCGA_HT_7882_19970125", baseline_dice: 0.48, unet_dice: 0.891 },
        { patient_id: "TCGA_HT_7605_19950916", baseline_dice: 0.08, unet_dice: 0.912 },
        { patient_id: "TCGA_FG_7637_20000922", baseline_dice: 0.076, unet_dice: 0.913 },
        { patient_id: "TCGA_DU_A5TS_19970726", baseline_dice: 0.034, unet_dice: 0.919 },
        { patient_id: "TCGA_DU_7306_19930512", baseline_dice: 0.005, unet_dice: 0.923 },
        { patient_id: "TCGA_HT_7686_19950629", baseline_dice: 0.344, unet_dice: 0.933 },
        { patient_id: "TCGA_HT_A61A_20000127", baseline_dice: 0.002, unet_dice: 0.934 },
        { patient_id: "TCGA_DU_6407_19860514", baseline_dice: 0.146, unet_dice: 0.937 },
        { patient_id: "TCGA_DU_7301_19911112", baseline_dice: 0.019, unet_dice: 0.949 },
        { patient_id: "TCGA_CS_6666_20011109", baseline_dice: 0.215, unet_dice: 0.95 },
        { patient_id: "TCGA_CS_6290_20000917", baseline_dice: 0.133, unet_dice: 0.952 },
      ],
    },
  };

  function renderBenchmark(benchmark) {
    const s = benchmark.summary;
    if (els.benchMeanDice) els.benchMeanDice.textContent = Number(s.unet_mean_dice).toFixed(3);
    if (els.benchMedianDice) els.benchMedianDice.textContent = Number(s.unet_median_dice).toFixed(3);
    if (els.benchFalseAlarm) els.benchFalseAlarm.textContent = `${Number(s.unet_false_alarm_rate_pct).toFixed(1)}%`;
    if (els.benchFalseAlarmSub) {
      els.benchFalseAlarmSub.textContent =
        `${s.unet_false_alarm_slices} / ${s.tumor_free_slices} tumor-free slices (baseline: ${s.baseline_false_alarm_rate_pct}%)`;
    }

    els.patientTable.innerHTML = "";
    for (const row of benchmark.per_patient) {
      const item = document.createElement("div");
      item.className = "patient-row";

      const idEl = document.createElement("span");
      idEl.className = "patient-id";
      idEl.title = row.patient_id;
      idEl.textContent = row.patient_id;

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-unet";
      fill.style.width = `${Math.max(0, Math.min(100, row.unet_dice * 100))}%`;
      track.appendChild(fill);

      const score = document.createElement("span");
      score.className = "patient-score";
      score.innerHTML = `${row.unet_dice.toFixed(3)} <span class="patient-base">(${row.baseline_dice.toFixed(2)})</span>`;

      item.append(idEl, track, score);
      els.patientTable.appendChild(item);
    }
  }

  function applyInfo(info) {
    if (info.samples && info.samples.length > 0) {
      els.samplesBlock.hidden = false;
      els.sampleList.innerHTML = "";
      for (const sample of info.samples) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-pill";
        btn.dataset.filename = sample.filename;

        const thumb = document.createElement("img");
        thumb.className = "sample-thumb";
        thumb.src = sample.url;
        thumb.alt = sample.label;

        const label = document.createElement("span");
        label.textContent = sample.label;

        btn.append(thumb, label);
        btn.addEventListener("click", () => selectSample(sample));
        els.sampleList.appendChild(btn);
      }
    }

    if (info.benchmark) {
      renderBenchmark(info.benchmark);
    }
  }

  async function init() {
    syncControls();
    applyInfo(FALLBACK_INFO);
    // Preload ONNX model in the background immediately
    ensureSession().catch(() => {});

    try {
      const resp = await fetch("/data/benchmark.json");
      if (!resp.ok) return;
      const info = await resp.json();
      applyInfo(info);
    } catch {
      // Built-in fallback already rendered
    }
  }

  els.sliceInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) selectSliceFile(file);
  });

  els.sliceDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.sliceDropzone.classList.add("drag-over");
  });

  els.sliceDropzone.addEventListener("dragleave", () => {
    els.sliceDropzone.classList.remove("drag-over");
  });

  els.sliceDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.sliceDropzone.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file) selectSliceFile(file);
  });

  els.maskInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    state.maskFile = file;
    els.maskLabel.textContent = file.name;
    syncControls();
    if (state.cached) {
      state.cached.trueMask = await decodeTrueMask(file);
      renderFromCached();
    } else if (hasScanSelected()) {
      runAnalysis();
    }
  });

  els.clearMaskBtn.addEventListener("click", () => {
    state.maskFile = null;
    els.maskInput.value = "";
    els.maskLabel.textContent = "Upload ground-truth mask to compute Dice & IoU";
    syncControls();
    if (state.cached) {
      state.cached.trueMask = null;
      renderFromCached();
    }
  });

  els.clearAllBtn.addEventListener("click", () => {
    state.sliceFile = null;
    state.sampleUrl = null;
    state.sampleName = null;
    state.maskFile = null;
    els.sliceInput.value = "";
    els.maskInput.value = "";
    els.sliceDropLabel.textContent = "Upload MRI slice";
    els.maskLabel.textContent = "Upload ground-truth mask to compute Dice & IoU";
    highlightActiveSample(null);
    resetResults();
    syncControls();
  });

  function syncThresholdMarker() {
    const t = Number(els.thresholdSlider.value);
    if (els.scaleThresholdMarker) {
      els.scaleThresholdMarker.style.left = `${(t * 100).toFixed(0)}%`;
    }
    if (els.scaleCenterLabel) {
      els.scaleCenterLabel.textContent = `${t.toFixed(2)} cutoff`;
    }
  }

  // Live instant re-rendering when adjusting threshold or opacity
  els.thresholdSlider.addEventListener("input", () => {
    els.thresholdValue.textContent = Number(els.thresholdSlider.value).toFixed(2);
    syncThresholdMarker();
    if (state.cached) renderFromCached();
  });

  els.opacitySlider.addEventListener("input", () => {
    els.opacityValue.textContent = Number(els.opacitySlider.value).toFixed(2);
    if (state.cached) renderFromCached();
  });

  if (els.heatmapFrame && els.heatmapReadout) {
    els.heatmapFrame.addEventListener("mousemove", (e) => {
      if (!state.cached) return;
      const rect = els.imgHeatmap.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const x = Math.min(SIZE - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * SIZE)));
      const y = Math.min(SIZE - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * SIZE)));
      const p = state.cached.probs[y * SIZE + x];
      const tag = p >= 0.25 && p <= 0.75 ? " · Unsure" : p > Number(els.thresholdSlider.value) ? " · Tumor" : "";
      els.heatmapReadout.textContent = `p = ${p.toFixed(2)}${tag}`;
      els.heatmapReadout.hidden = false;
    });
    els.heatmapFrame.addEventListener("mouseleave", () => {
      els.heatmapReadout.hidden = true;
    });
  }

  syncThresholdMarker();

  els.analyzeBtn.addEventListener("click", runAnalysis);

  els.togglePatientsBtn.addEventListener("click", () => {
    const nextHidden = !els.patientDrawer.hidden;
    els.patientDrawer.hidden = nextHidden;
    els.togglePatientsBtn.textContent = nextHidden
      ? "Show per-patient breakdown"
      : "Hide per-patient breakdown";
  });

  init();
})();
