const fileInput = document.getElementById("file-input");
const uploadZone = document.getElementById("upload-zone");
const processButton = document.getElementById("process-button");
const resetButton = document.getElementById("reset-button");
const sourceImage = document.getElementById("source-image");
const previewCanvas = document.getElementById("preview-canvas");
const emptyState = document.getElementById("empty-state");
const resultList = document.getElementById("result-list");
const fileMeta = document.getElementById("file-meta");
const fileName = document.getElementById("file-name");
const fileSize = document.getElementById("file-size");
const statusText = document.getElementById("status-text");
const statusDot = document.querySelector(".status-dot");
const statDetections = document.getElementById("stat-detections");
const statElapsed = document.getElementById("stat-elapsed");
const statModel = document.getElementById("stat-model");

let selectedFile = null;
let sourceUrl = null;
let latestResult = null;

function setStatus(kind, text) {
  statusDot.className = `status-dot ${kind}`;
  statusText.textContent = text;
}

function resetResults(message = "Run the detector to populate plate crops and OCR output.") {
  resultList.innerHTML = `<div class="result-empty">${message}</div>`;
  statDetections.textContent = "0";
  statElapsed.textContent = "0 ms";
  statModel.textContent = "local";
  latestResult = null;
}

function clearPreview() {
  const context = previewCanvas.getContext("2d");
  context.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
  previewCanvas.style.display = "none";
  emptyState.hidden = false;
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / 1024 ** index;
  return `${value.toFixed(value >= 10 || index === 0 ? 0 : 1)} ${units[index]}`;
}

function drawPreview(detections = []) {
  if (!sourceImage.naturalWidth || !sourceImage.naturalHeight) return;

  previewCanvas.width = sourceImage.naturalWidth;
  previewCanvas.height = sourceImage.naturalHeight;

  const context = previewCanvas.getContext("2d");
  context.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
  context.drawImage(sourceImage, 0, 0);

  detections.forEach((detection, index) => {
    const { left, top, right, bottom } = detection.bbox;
    const width = right - left;
    const height = bottom - top;
    const hue = 18 + index * 32;

    context.save();
    context.strokeStyle = `hsl(${hue}, 76%, 46%)`;
    context.lineWidth = Math.max(3, sourceImage.naturalWidth / 180);
    context.fillStyle = "rgba(24, 22, 18, 0.84)";
    context.font = `${Math.max(16, sourceImage.naturalWidth / 40)}px Avenir Next, sans-serif`;
    context.strokeRect(left, top, width, height);

    const label = `${detection.plate_text || "plate"} · ${(detection.confidence * 100).toFixed(1)}%`;
    const metrics = context.measureText(label);
    const labelHeight = Math.max(24, sourceImage.naturalWidth / 26);
    const labelWidth = metrics.width + 18;
    const labelTop = Math.max(0, top - labelHeight - 8);

    context.fillRect(left, labelTop, labelWidth, labelHeight);
    context.fillStyle = "#fffaf2";
    context.fillText(label, left + 9, labelTop + labelHeight - 8);
    context.restore();
  });

  previewCanvas.style.display = "block";
  emptyState.hidden = true;
}

function createCropCanvas(detection) {
  const { left, top, right, bottom } = detection.bbox;
  const cropWidth = Math.max(1, right - left);
  const cropHeight = Math.max(1, bottom - top);
  const canvas = document.createElement("canvas");
  canvas.width = cropWidth;
  canvas.height = cropHeight;
  const context = canvas.getContext("2d");
  context.drawImage(sourceImage, left, top, cropWidth, cropHeight, 0, 0, cropWidth, cropHeight);
  return canvas;
}

function renderResultCards(response) {
  if (!response.detections.length) {
    resetResults("No plate detections were returned for this image.");
    drawPreview([]);
    statElapsed.textContent = `${response.elapsed_ms} ms`;
    statModel.textContent = response.model_id.split("/").pop();
    return;
  }

  resultList.innerHTML = "";
  response.detections.forEach((detection, index) => {
    const card = document.createElement("article");
    card.className = "result-card";

    const kicker = document.createElement("div");
    kicker.className = "result-kicker";
    kicker.textContent = `Plate ${index + 1}`;

    const text = document.createElement("div");
    text.className = "result-text";
    text.textContent = detection.plate_text || "No OCR text";

    const meta = document.createElement("div");
    meta.className = "meta-grid";
    meta.innerHTML = `
      <div><span>Confidence</span><strong>${(detection.confidence * 100).toFixed(1)}%</strong></div>
      <div><span>Crop Size</span><strong>${detection.crop_width} × ${detection.crop_height}</strong></div>
      <div><span>Class</span><strong>${detection.class}</strong></div>
      <div><span>Bounds</span><strong>${detection.bbox.left}, ${detection.bbox.top}</strong></div>
    `;

    const cropCanvas = createCropCanvas(detection);
    const cropFrame = document.createElement("div");
    cropFrame.className = "result-crop-frame";
    cropFrame.appendChild(cropCanvas);

    card.append(kicker, cropFrame, text, meta);
    resultList.appendChild(card);
  });

  statDetections.textContent = String(response.detections.length);
  statElapsed.textContent = `${response.elapsed_ms} ms`;
  statModel.textContent = response.model_id.split("/").pop();
  drawPreview(response.detections);
}

function setFile(file) {
  selectedFile = file;
  processButton.disabled = !selectedFile;

  if (!file) {
    fileMeta.hidden = true;
    if (sourceUrl) {
      URL.revokeObjectURL(sourceUrl);
      sourceUrl = null;
    }
    sourceImage.removeAttribute("src");
    clearPreview();
    setStatus("idle", "Waiting for an image");
    resetResults();
    return;
  }

  fileMeta.hidden = false;
  fileName.textContent = file.name;
  fileSize.textContent = formatBytes(file.size);
  setStatus("idle", "Image ready to process");
  resetResults();

  if (sourceUrl) URL.revokeObjectURL(sourceUrl);
  sourceUrl = URL.createObjectURL(file);
  sourceImage.src = sourceUrl;
}

fileInput.addEventListener("change", (event) => {
  const [file] = event.target.files || [];
  setFile(file || null);
});

sourceImage.addEventListener("load", () => drawPreview([]));

["dragenter", "dragover"].forEach((eventName) => {
  uploadZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadZone.classList.add("is-active");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  uploadZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadZone.classList.remove("is-active");
  });
});

uploadZone.addEventListener("drop", (event) => {
  const [file] = event.dataTransfer.files || [];
  if (!file || !file.type.startsWith("image/")) return;
  fileInput.files = event.dataTransfer.files;
  setFile(file);
});

resetButton.addEventListener("click", () => {
  fileInput.value = "";
  setFile(null);
});

processButton.addEventListener("click", async () => {
  if (!selectedFile) return;

  const formData = new FormData();
  formData.append("file", selectedFile);

  processButton.disabled = true;
  setStatus("processing", "Running local detector and OCR");

  try {
    const response = await fetch("/v1/plates/recognize-local", {
      method: "POST",
      body: formData,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Request failed");
    }

    latestResult = payload;
    renderResultCards(payload);
    setStatus("success", `Processed ${payload.detections.length} plate(s) successfully`);
  } catch (error) {
    resetResults(error.message);
    drawPreview([]);
    setStatus("error", error.message || "Processing failed");
  } finally {
    processButton.disabled = !selectedFile;
  }
});

setFile(null);
