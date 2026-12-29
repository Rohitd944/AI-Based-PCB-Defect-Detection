const fs = require("fs");
const path = require("path");
const express = require("express");
const config = require("../config");
const { upload, validateImage, clamp } = require("../util/upload");
const { loadMat, saveMat, uniqueFilename } = require("../util/image");
const { predictRaw } = require("../services/yolo");
const { filterTinyBoxes, nmsMerge, annotate } = require("../services/postprocess");
const { generateAnalysis } = require("../services/analysis");
const { recordInspection } = require("../services/history");

const router = express.Router();

router.post("/predict", upload.single("file"), async (req, res) => {
  validateImage(req.file);

  const conf = clamp(req.body.confidence, 0.05, 0.95, 0.25);
  const iou = clamp(req.body.iou, 0.10, 0.90, 0.40);

  const uploadName = uniqueFilename(req.file.originalname);
  const uploadPath = path.join(config.UPLOADS_DIR, uploadName);
  fs.writeFileSync(uploadPath, req.file.buffer);

  const bgr = await loadMat(uploadPath);
  let detections;
  let annotated;
  try {
    const raw = await predictRaw(bgr, conf);
    const filtered = filterTinyBoxes(raw, bgr.cols, bgr.rows);
    // Class-aware NMS + density caps remove duplicate / flood detections.
    detections = nmsMerge(filtered, iou, 5, 12);
    annotated = await annotate(bgr, detections);
  } finally {
    bgr.delete();
  }

  const resultName = `${path.parse(uploadName).name}_result.jpg`;
  const resultPath = path.join(config.RESULTS_DIR, resultName);
  await saveMat(annotated, resultPath, 95);
  annotated.delete();

  const analysis = generateAnalysis(detections, req.file.originalname);
  await recordInspection({
    inspection_id: analysis.inspection_id,
    mode: "yolo",
    filename: req.file.originalname,
    verdict: analysis.verdict,
    status: analysis.inspection_status,
    total_detections: detections.length,
    summary: analysis,
  });

  res.json({
    status: "success",
    filename: req.file.originalname,
    total_detections: detections.length,
    detections,
    result_image_url: `${req.protocol}://${req.get("host")}/results/${resultName}`,
    analysis,
    confidence_threshold: conf,
  });
});

module.exports = router;
