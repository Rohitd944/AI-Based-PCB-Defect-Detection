const ort = require("onnxruntime-node");
const config = require("../config");
const { getCv } = require("../util/image");

const IMG_SIZE = 640;

let sessionPromise = null;

function getSession() {
  if (!sessionPromise) {
    sessionPromise = ort.InferenceSession.create(config.MODEL_PATH, {
      executionProviders: ["cpu"],
    });
  }
  return sessionPromise;
}

function getModelInfo() {
  return {
    model_path: config.MODEL_PATH,
    classes: config.CLASSES,
  };
}

/** Letterbox to 640x640 (Ultralytics-compatible), BGR -> RGB, NCHW float32. */
async function preprocess(bgr) {
  const cv = await getCv();
  const h = bgr.rows;
  const w = bgr.cols;
  const scale = Math.min(IMG_SIZE / w, IMG_SIZE / h);
  const newW = Math.max(1, Math.round(w * scale));
  const newH = Math.max(1, Math.round(h * scale));
  const padX = Math.floor((IMG_SIZE - newW) / 2);
  const padY = Math.floor((IMG_SIZE - newH) / 2);

  const resized = new cv.Mat();
  cv.resize(bgr, resized, new cv.Size(newW, newH), 0, 0, cv.INTER_LINEAR);

  const padded = new cv.Mat();
  cv.copyMakeBorder(
    resized,
    padded,
    padY,
    IMG_SIZE - newH - padY,
    padX,
    IMG_SIZE - newW - padX,
    cv.BORDER_CONSTANT,
    new cv.Scalar(114, 114, 114, 0)
  );

  const rgb = new cv.Mat();
  cv.cvtColor(padded, rgb, cv.COLOR_BGR2RGB);

  const plane = IMG_SIZE * IMG_SIZE;
  const input = new Float32Array(3 * plane);
  const pixels = rgb.data;
  for (let i = 0; i < plane; i++) {
    const p = i * 3;
    input[i] = pixels[p] / 255;
    input[plane + i] = pixels[p + 1] / 255;
    input[2 * plane + i] = pixels[p + 2] / 255;
  }

  resized.delete();
  padded.delete();
  rgb.delete();
  return { input, scale, padX, padY };
}

/** Run YOLOv8 ONNX inference and return raw detections in original image coordinates. */
async function predictRaw(bgr, conf = 0.25) {
  const { input, scale, padX, padY } = await preprocess(bgr);
  const session = await getSession();
  const tensor = new ort.Tensor("float32", input, [1, 3, IMG_SIZE, IMG_SIZE]);
  const output = await session.run({ [session.inputNames[0]]: tensor });
  const raw = output[session.outputNames[0]];
  const data = raw.data;
  const [, rows, anchors] = raw.dims;
  const numClasses = rows - 4;
  const detections = [];

  for (let a = 0; a < anchors; a++) {
    let bestClass = 0;
    let bestScore = 0;
    for (let c = 0; c < numClasses; c++) {
      const score = data[(4 + c) * anchors + a];
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }
    if (bestScore < conf) continue;

    const cx = data[0 * anchors + a];
    const cy = data[1 * anchors + a];
    const bw = data[2 * anchors + a];
    const bh = data[3 * anchors + a];

    detections.push({
      type: config.CLASSES[bestClass] || `Class ${bestClass}`,
      confidence: Number(bestScore.toFixed(3)),
      bbox: [
        Math.round((cx - bw / 2 - padX) / scale),
        Math.round((cy - bh / 2 - padY) / scale),
        Math.round((cx + bw / 2 - padX) / scale),
        Math.round((cy + bh / 2 - padY) / scale),
      ],
    });
  }
  return detections;
}

module.exports = { getSession, getModelInfo, predictRaw };
