const path = require("path");
const multer = require("multer");
const config = require("../config");

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: config.MAX_IMAGE_BYTES },
});

function validateImage(file) {
  if (!file || !file.originalname) {
    const err = new Error("No file selected.");
    err.status = 400;
    throw err;
  }
  const ext = path.extname(file.originalname).toLowerCase();
  if (!config.ALLOWED_EXTENSIONS.has(ext)) {
    const err = new Error("Only JPG, JPEG and PNG images are allowed.");
    err.status = 400;
    throw err;
  }
}

function clamp(value, min, max, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? Math.max(min, Math.min(max, n)) : fallback;
}

module.exports = { upload, validateImage, clamp };
