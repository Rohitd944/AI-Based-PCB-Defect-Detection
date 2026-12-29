const fs = require("fs");
const path = require("path");
const mongoose = require("mongoose");
const config = require("../config");

let useMongo = false;
let InspectionModel = null;

const localFile = path.join(config.BASE_DIR, "history.jsonl");

const inspectionSchema = new mongoose.Schema(
  {
    inspection_id: { type: String, required: true },
    mode: { type: String, enum: ["yolo", "hybrid"], required: true },
    filename: { type: String, required: true },
    verdict: { type: String },
    status: { type: String },
    total_detections: { type: Number, default: 0 },
    summary: { type: mongoose.Schema.Types.Mixed },
  },
  { timestamps: true }
);

/** Use MongoDB when MONGODB_URI is set; otherwise keep a local JSONL log. */
async function initHistory() {
  const uri = process.env.MONGODB_URI;
  if (!uri) {
    console.log("History store: local JSONL (set MONGODB_URI to enable MongoDB)");
    return;
  }
  try {
    await mongoose.connect(uri, { serverSelectionTimeoutMS: 3000 });
    InspectionModel = mongoose.model("Inspection", inspectionSchema);
    useMongo = true;
    console.log("History store: MongoDB connected");
  } catch (err) {
    console.warn("MongoDB unavailable, falling back to local history:", err.message);
    useMongo = false;
  }
}

async function recordInspection(doc) {
  const entry = { ...doc, created_at: new Date().toISOString() };
  if (useMongo && InspectionModel) {
    try {
      await InspectionModel.create(entry);
      return;
    } catch (err) {
      console.warn("Could not write inspection to MongoDB:", err.message);
    }
  }
  fs.appendFileSync(localFile, JSON.stringify(entry) + "\n", "utf-8");
  // Keep the local log bounded so a long-running demo does not grow forever.
  const lines = fs.readFileSync(localFile, "utf-8").trim().split("\n");
  if (lines.length > 500) {
    fs.writeFileSync(localFile, lines.slice(-500).join("\n") + "\n", "utf-8");
  }
}

async function listInspections(limit = 20) {
  const cap = Math.max(1, Math.min(100, limit));
  if (useMongo && InspectionModel) {
    try {
      return await InspectionModel.find()
        .sort({ created_at: -1 })
        .limit(cap)
        .lean();
    } catch (err) {
      console.warn("Could not read inspections from MongoDB:", err.message);
    }
  }
  if (!fs.existsSync(localFile)) return [];
  return fs
    .readFileSync(localFile, "utf-8")
    .trim()
    .split("\n")
    .filter(Boolean)
    .slice(-cap)
    .reverse()
    .map((line) => {
      try {
        return JSON.parse(line);
      } catch {
        return null;
      }
    })
    .filter(Boolean);
}

function historyBackend() {
  return useMongo ? "mongodb" : "local";
}

module.exports = { initHistory, recordInspection, listInspections, historyBackend };
