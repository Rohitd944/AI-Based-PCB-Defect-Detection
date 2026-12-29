const fs = require("fs");
const path = require("path");
const express = require("express");
const config = require("../config");
const { upload, validateImage, clamp } = require("../util/upload");
const { decodeUpload, uniqueFilename } = require("../util/image");
const { runHybridInspection } = require("../services/hybrid_inspection");
const { recordInspection } = require("../services/history");

const router = express.Router();

router.post("/inspect/hybrid", upload.fields([
  { name: "file", maxCount: 1 },
  { name: "reference", maxCount: 1 },
]), async (req, res) => {
  const testingFile = req.files?.file?.[0];
  const referenceFile = req.files?.reference?.[0];
  validateImage(testingFile);
  if (referenceFile) validateImage(referenceFile);

  const store = req.app.locals.referenceStore;
  let referenceEntry = null;
  if (referenceFile) {
    const bgr = await decodeUpload(referenceFile.buffer);
    try {
      const meta = await store.save(bgr, referenceFile.originalname);
      referenceEntry = await store.get(meta.reference_id);
    } finally {
      bgr.delete();
    }
  } else if (req.body.reference_id) {
    referenceEntry = await store.get(req.body.reference_id);
    if (!referenceEntry) {
      return res.status(404).json({ detail: "Reference image not found." });
    }
  } else {
    referenceEntry = await store.latest();
  }

  if (!referenceEntry) {
    return res.status(400).json({ detail: "A reference PCB image is required. Upload one to /reference first." });
  }

  const uploadPath = path.join(config.UPLOADS_DIR, uniqueFilename(testingFile.originalname));
  fs.writeFileSync(uploadPath, testingFile.buffer);

  const confidence = clamp(req.body.confidence, 0.05, 0.95, 0.25);
  const iou = clamp(req.body.iou, 0.10, 0.90, 0.40);
  const diffThreshold = clamp(req.body.diff_threshold, 6.0, 60.0, 18.0);

  const result = await runHybridInspection(uploadPath, referenceEntry, confidence, iou, diffThreshold);
  const base = `${req.protocol}://${req.get("host")}`;
  result.images = Object.fromEntries(
    Object.entries(result.images).map(([key, p]) => [p ? `${key}_url` : key, p ? `${base}/results/${path.basename(p)}` : null])
  );
  result.reference.image_url = `${base}/references/${result.reference.reference_id}.jpg`;

  await recordInspection({
    inspection_id: result.inspection_id,
    mode: "hybrid",
    filename: result.testing.filename,
    verdict: result.verdict,
    status: result.verdict,
    total_detections: result.detections.length,
    summary: result.summary,
  });

  res.json(result);
});

module.exports = router;
