const form = document.getElementById("ocr-form");
const fileInput = document.getElementById("file");
const countrySelect = document.getElementById("country");
const taskSelect = document.getElementById("task");
const thaiLayoutField = document.getElementById("thai-layout-field");
const classIdSelect = document.getElementById("class-id");
const submitButton = document.getElementById("submit-button");
const resetButton = document.getElementById("reset-button");
const statusNode = document.getElementById("status");
const endpointTagNode = document.getElementById("endpoint-tag");
const taskHelpNode = document.getElementById("task-help");
const fileHelpNode = document.getElementById("file-help");
const resultsSection = document.getElementById("results");
const previewImage = document.getElementById("preview-image");
const previewEmpty = document.getElementById("preview-empty");
const resultCropImage = document.getElementById("result-crop-image");
const resultCropEmpty = document.getElementById("result-crop-empty");
const plateCardNode = document.getElementById("plate-card");
const resolvedCountryNode = document.getElementById("resolved-country");
const plateProvinceNode = document.getElementById("plate-province");
const plateTextNode = document.getElementById("plate-text");

let previewUrl = "";

function getEndpoint(task) {
  return task === "recognize" ? "/v1/plates/recognize" : "/v1/plates/ocr";
}

function syncTaskUi() {
  const task = taskSelect.value || "recognize";
  const isRecognize = task === "recognize";
  endpointTagNode.textContent = `POST ${getEndpoint(task)}`;
  taskHelpNode.textContent = isRecognize
    ? "Best for full vehicle images. This mode first detects the plate, then runs OCR."
    : "Use this only when the uploaded image is already a cropped plate.";
  fileHelpNode.textContent = isRecognize
    ? "Upload a full vehicle image or a larger scene. The system will detect the plate first."
    : "Upload a cropped license plate image for OCR only.";
}

function syncCountryUi() {
  const country = countrySelect.value || "auto";
  const showThaiLayout = country === "thailand";
  thaiLayoutField.hidden = !showThaiLayout;
  if (!showThaiLayout) {
    classIdSelect.value = "0";
  }
}

function setStatus(message, isError = false) {
  statusNode.textContent = message;
  statusNode.classList.toggle("error", isError);
}

function clearPreview() {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = "";
  }
  previewImage.hidden = true;
  previewImage.removeAttribute("src");
  previewEmpty.hidden = false;
}

function clearResults() {
  resolvedCountryNode.textContent = "country";
  plateProvinceNode.textContent = "";
  plateProvinceNode.hidden = true;
  plateCardNode.classList.add("compact");
  plateTextNode.textContent = "-";
  resultCropImage.hidden = true;
  resultCropImage.removeAttribute("src");
  resultCropEmpty.hidden = false;
}

function updatePreview(file) {
  clearPreview();
  if (!file) {
    return;
  }

  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  previewImage.hidden = false;
  previewEmpty.hidden = true;
}

function readProvince(payload) {
  const topLevel = payload.best_result?.metadata?.recognized_province;
  if (topLevel && (topLevel.name || topLevel.code)) {
    return topLevel;
  }

  const firstPlate = payload.best_result?.plates?.[0];
  return firstPlate?.metadata?.province || {};
}

function renderResult(payload) {
  const bestResult = payload.best_result || {};
  const firstPlate = bestResult.plates?.[0] || {};
  const province = readProvince(payload);
  const cropImage = firstPlate?.metadata?.crop_image_data_url || "";
  const plateText = firstPlate.text || "-";
  const provinceName = province.name || "";

  resolvedCountryNode.textContent = payload.resolved_country || "-";
  plateProvinceNode.textContent = provinceName;
  plateProvinceNode.hidden = !provinceName;
  plateCardNode.classList.toggle("compact", !provinceName);
  plateTextNode.textContent = plateText;
  if (cropImage) {
    resultCropImage.src = cropImage;
    resultCropImage.hidden = false;
    resultCropEmpty.hidden = true;
  } else if (previewImage.src) {
    resultCropImage.src = previewImage.src;
    resultCropImage.hidden = false;
    resultCropEmpty.hidden = true;
  }
}

taskSelect.addEventListener("change", () => {
  syncTaskUi();
  clearResults();
  setStatus(
    taskSelect.value === "recognize"
      ? "Recognize mode selected. Plate detection is enabled."
      : "OCR-only mode selected. Upload a cropped plate image.",
  );
});

countrySelect.addEventListener("change", () => {
  syncCountryUi();
  clearResults();
  setStatus(
    countrySelect.value === "thailand"
      ? "Thailand mode selected. You can switch between car and motorcycle plate layouts."
      : "Country updated.",
  );
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  updatePreview(file);
  clearResults();
  setStatus(file ? `Selected ${file.name}` : "Ready for upload.");
});

resetButton.addEventListener("click", () => {
  form.reset();
  clearPreview();
  clearResults();
  countrySelect.value = "auto";
  taskSelect.value = "recognize";
  classIdSelect.value = "0";
  syncTaskUi();
  syncCountryUi();
  setStatus("Ready for upload.");
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const file = fileInput.files?.[0];
  if (!file) {
    setStatus("Please choose an image file first.", true);
    return;
  }

  const country = countrySelect.value || "auto";
  const task = taskSelect.value || "recognize";
  const classId = country === "thailand" ? classIdSelect.value || "0" : "0";
  const endpoint = getEndpoint(task);
  const formData = new FormData();
  formData.append("file", file);

  submitButton.disabled = true;
  clearResults();
  setStatus(
    task === "recognize"
      ? `Running detection + OCR for ${country}...`
      : `Running OCR-only for ${country}...`,
  );

  try {
    const query = new URLSearchParams({
      country,
      class_id: classId,
    });
    const response = await fetch(`${endpoint}?${query.toString()}`, {
      method: "POST",
      body: formData,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "OCR request failed.");
    }

    renderResult(payload);
    setStatus(
      task === "recognize"
        ? `Detection + OCR complete. Resolved country: ${payload.resolved_country}.`
        : `OCR complete. Resolved country: ${payload.resolved_country}.`,
    );
  } catch (error) {
    setStatus(error.message || "OCR request failed.", true);
  } finally {
    submitButton.disabled = false;
  }
});

syncTaskUi();
syncCountryUi();
clearResults();
