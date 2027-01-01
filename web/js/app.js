// The page: pick or take a photo, send its pixels to the worker, show the answer.

const element = (/** @type {string} */ id) => /** @type {any} */ (document.getElementById(id));
const status = element("status");
const canvas = element("canvas");
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
// iPhone Safari cannot make a canvas above about 16.7 million pixels.
const CANVAS_PIXELS = 16_000_000;
// The size of the picture shown on the page. The models get their own copies.
const SHOWN = 1200;
let latest = 0;
let shownScale = 1;

// The pipeline shrinks the photo itself, the way Pillow does, so it gets every pixel the canvas holds.
async function pixels(/** @type {File} */ file) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const scale = Math.min(1, Math.sqrt(CANVAS_PIXELS / (bitmap.width * bitmap.height)));
  const width = Math.floor(bitmap.width * scale);
  const height = Math.floor(bitmap.height * scale);
  const full = document.createElement("canvas");
  full.width = width;
  full.height = height;
  const reader = /** @type {CanvasRenderingContext2D} */ (
    full.getContext("2d", { willReadFrequently: true })
  );
  reader.drawImage(bitmap, 0, 0, width, height);
  const rgba = reader.getImageData(0, 0, width, height).data;
  full.width = full.height = 0; // Safari frees a canvas's memory only when it is resized
  const data = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4) {
    data[j++] = rgba[i];
    data[j++] = rgba[i + 1];
    data[j++] = rgba[i + 2];
  }

  const show = Math.min(1, SHOWN / Math.max(width, height));
  canvas.width = Math.round(width * show);
  canvas.height = Math.round(height * show);
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  canvas.hidden = false;
  bitmap.close();
  shownScale = canvas.width / width;
  return { data, width, height };
}

worker.onmessage = ({ data }) => {
  if (data.kind === "loading") status.textContent = `Loading models ${data.done} of ${data.of}`;
  if (data.kind === "ready") status.textContent = "Ready";
  if (data.kind === "failed") status.textContent = `Something went wrong: ${data.message}`;
  if (data.kind !== "answer" || data.id !== latest) return;
  if (!data.found) {
    status.textContent = "No face found. Try a straight, well lit photo.";
    return;
  }
  const { bmi } = data.found;
  const box = data.found.box.map((/** @type {number} */ side) => side * shownScale);
  status.textContent = `Estimated BMI: ${bmi.toFixed(1)}`;
  const context = canvas.getContext("2d");
  context.strokeStyle = "#0f0";
  context.lineWidth = Math.max(2, canvas.width / 300);
  context.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
};
worker.onerror = () => {
  status.textContent = "The models could not start in this browser.";
};

for (const input of document.querySelectorAll("input[type=file]")) {
  input.addEventListener("change", async (event) => {
    const [file] = /** @type {any} */ (event.target).files;
    if (!file) return;
    /** @type {any} */ (event.target).value = "";
    status.textContent = "Working on the photo";
    try {
      const photo = await pixels(file);
      worker.postMessage({ id: ++latest, photo }, [photo.data.buffer]);
    } catch {
      status.textContent = "This file could not be opened as a photo.";
    }
  });
}

if ("serviceWorker" in navigator) navigator.serviceWorker.register("./sw.js");
status.textContent = "Loading models. The first visit downloads about 200 MB, so use Wi-Fi.";
worker.postMessage({});
