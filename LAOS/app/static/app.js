const form = document.getElementById("detect-form");
const fileInput = document.getElementById("file-input");
const uploadBox = document.querySelector(".upload-box");
const submitButton = document.getElementById("submit-button");
const fileName = document.getElementById("file-name");
const originalPreview = document.getElementById("original-preview");
const originalPlaceholder = document.getElementById("original-placeholder");
const resultPreview = document.getElementById("result-preview");
const resultPlaceholder = document.getElementById("result-placeholder");
const resultCount = document.getElementById("result-count");
const summaryPlateModel = document.getElementById("summary-plate-model");
const summaryOcrModel = document.getElementById("summary-ocr-model");
const summarySize = document.getElementById("summary-size");
const summaryThreshold = document.getElementById("summary-threshold");
const detectionsList = document.getElementById("detections-list");
const statusBadge = document.getElementById("status-badge");
const errorBox = document.getElementById("error-box");

function setStatus(text, className) {
  statusBadge.textContent = text;
  statusBadge.className = className;
}

function showOriginalPreview(file) {
  fileName.textContent = file.name;
  originalPreview.src = URL.createObjectURL(file);
  originalPreview.hidden = false;
  originalPlaceholder.hidden = true;
}

function clearError() {
  errorBox.hidden = true;
  errorBox.textContent = "";
}

function showError(message) {
  errorBox.hidden = false;
  errorBox.textContent = message;
}

function formatLines(lines) {
  if (!lines || !lines.length) {
    return '<span class="plate-empty">ไม่สามารถอ่านข้อความจากป้ายนี้ได้</span>';
  }

  return lines.map((line) => `<span>${line}</span>`).join("");
}

function renderPlates(plates) {
  if (!plates.length) {
    detectionsList.innerHTML = '<p class="empty-text">ไม่พบป้ายทะเบียนในภาพนี้</p>';
    return;
  }

  detectionsList.innerHTML = plates
    .map((plate) => {
      const detectionConfidence = (plate.detection.confidence * 100).toFixed(1);
      const cropSrc = `data:image/jpeg;base64,${plate.ocr_annotated_image_base64}`;
      const provinceText =
        plate.ocr.province && plate.ocr.province.name
          ? plate.ocr.province.name
          : "ไม่พบจังหวัด";
      const recognitionBlock = `
        <div class="plate-recognition">
          ${formatLines(plate.ocr.lines)}
          <span class="plate-recognition-meta">${provinceText}</span>
        </div>
      `;
      return `
        <article class="plate-card">
          <div class="plate-card-media">
            <img src="${cropSrc}" alt="Plate ${plate.index} OCR preview" />
          </div>
          <div class="plate-card-body">
            <div class="detection-title">
              <strong>Plate #${plate.index}</strong>
              <span class="tag">detect ${detectionConfidence}%</span>
            </div>
            ${recognitionBlock}
          </div>
        </article>
      `;
    })
    .join("");
}

fileInput.addEventListener("change", () => {
  const [file] = fileInput.files;
  if (!file) {
    return;
  }
  clearError();
  showOriginalPreview(file);
});

["dragenter", "dragover"].forEach((eventName) => {
  uploadBox.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadBox.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  uploadBox.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadBox.classList.remove("dragover");
  });
});

uploadBox.addEventListener("drop", (event) => {
  const [file] = event.dataTransfer.files;
  if (!file) {
    return;
  }

  const dataTransfer = new DataTransfer();
  dataTransfer.items.add(file);
  fileInput.files = dataTransfer.files;
  clearError();
  showOriginalPreview(file);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const [file] = fileInput.files;
  if (!file) {
    showError("กรุณาเลือกไฟล์ภาพก่อนเริ่มตรวจจับ");
    return;
  }

  clearError();
  submitButton.disabled = true;
  submitButton.textContent = "กำลังประมวลผล...";
  setStatus("กำลัง detect + OCR", "status-loading");
  resultCount.textContent = "กำลังคำนวณ...";

  try {
    const formData = new FormData(form);
    const response = await fetch("/api/detect", {
      method: "POST",
      body: formData,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Detection failed");
    }

    resultPreview.src = `data:image/jpeg;base64,${payload.annotated_image_base64}`;
    resultPreview.hidden = false;
    resultPlaceholder.hidden = true;
    resultCount.textContent = `${payload.count} plates / ${payload.ocr_count} OCR tokens`;
    summaryPlateModel.textContent = payload.plate_model;
    summaryOcrModel.textContent = payload.ocr_model;
    summarySize.textContent = `${payload.image_size.width} x ${payload.image_size.height}`;
    summaryThreshold.textContent =
      `det ${payload.settings.conf} / iou ${payload.settings.iou} / ocr ${payload.settings.ocr_conf} / ocr imgsz ${payload.settings.ocr_imgsz}`;
    renderPlates(payload.plates || []);
    setStatus("อ่านป้ายสำเร็จ", "status-success");
  } catch (error) {
    setStatus("เกิดข้อผิดพลาด", "status-error");
    resultCount.textContent = "ไม่สำเร็จ";
    showError(error.message || "เกิดข้อผิดพลาดระหว่างตรวจจับ");
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "เริ่มตรวจจับ";
  }
});
