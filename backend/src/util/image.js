const fs = require("fs");
const path = require("path");
const sharp = require("sharp");

let cvPromise = null;
let cvSync = null;

/** Load the OpenCV WASM module once (async initialisation). */
function getCv() {
  if (!cvPromise) {
    cvPromise = Promise.resolve(require("@techstark/opencv-js")).then((cv) => {
      cvSync = cv;
      return cv;
    });
  }
  return cvPromise;
}

function getCvSync() {
  if (!cvSync) throw new Error("OpenCV runtime is not initialised");
  return cvSync;
}

/** Decode an image file into an OpenCV BGR Mat. Caller owns the Mat. */
async function loadMat(filePath) {
  const cv = await getCv();
  const { data, info } = await sharp(filePath)
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const rgba = new cv.Mat(info.height, info.width, cv.CV_8UC4);
  rgba.data.set(data);
  const bgr = new cv.Mat();
  cv.cvtColor(rgba, bgr, cv.COLOR_RGBA2BGR);
  rgba.delete();
  return bgr;
}

/** Decode uploaded image bytes into an OpenCV BGR Mat. */
async function decodeUpload(buffer) {
  const cv = await getCv();
  const { data, info } = await sharp(buffer)
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const rgba = new cv.Mat(info.height, info.width, cv.CV_8UC4);
  rgba.data.set(data);
  const bgr = new cv.Mat();
  cv.cvtColor(rgba, bgr, cv.COLOR_RGBA2BGR);
  rgba.delete();
  return bgr;
}

/** Write an OpenCV BGR Mat to disk as a JPEG. */
async function saveMat(mat, filePath, quality = 92) {
  const cv = await getCv();
  const rgb = new cv.Mat();
  cv.cvtColor(mat, rgb, cv.COLOR_BGR2RGB);
  await sharp(Buffer.from(rgb.data), {
    raw: { width: rgb.cols, height: rgb.rows, channels: 3 },
  })
    .jpeg({ quality })
    .toFile(filePath);
  rgb.delete();
}

/** True deep copy (OpenCV.js WASM Mat.clone() shares the underlying buffer). */
function copyMat(src) {
  const cv = getCvSync();
  const dst = new cv.Mat(src.rows, src.cols, src.type());
  src.copyTo(dst);
  return dst;
}

function ensureDirs(...dirs) {
  for (const dir of dirs) fs.mkdirSync(dir, { recursive: true });
}

function uniqueFilename(originalName, prefix = "") {
  const token = Math.random().toString(16).slice(2, 10);
  return `${prefix}${token}_${path.basename(originalName)}`;
}

/** Approximate FONT_HERSHEY_SIMPLEX text dimensions (WASM build omits getTextSize). */
function cvTextSize(label, scale = 0.5, thickness = 1) {
  return {
    width: Math.round(label.length * 12 * scale + thickness),
    height: Math.round(21 * scale + thickness),
  };
}

module.exports = { getCv, getCvSync, copyMat, loadMat, decodeUpload, saveMat, ensureDirs, uniqueFilename, cvTextSize };
