const path = require("path");

const BASE_DIR = path.resolve(__dirname, "..");

module.exports = {
  BASE_DIR,
  RESULTS_DIR: path.join(BASE_DIR, "results"),
  UPLOADS_DIR: path.join(BASE_DIR, "uploads"),
  REFERENCES_DIR: path.join(BASE_DIR, "references"),
  MODEL_PATH: path.join(BASE_DIR, "models", "best.onnx"),

  ALLOWED_EXTENSIONS: new Set([".jpg", ".jpeg", ".png"]),
  MAX_IMAGE_BYTES: 25 * 1024 * 1024,
  ALLOWED_ORIGINS: [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://ai-powered-pcb-defects-detection.vercel.app",
  ],

  CLASSES: {
    0: "Open Circuit",
    1: "Short Circuit",
    2: "Mouse Bite",
    3: "Spur",
    4: "Spurious Copper",
    5: "Missing Hole",
  },
};
