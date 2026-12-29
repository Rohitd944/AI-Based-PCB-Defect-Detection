const express = require("express");
const { getModelInfo } = require("../services/yolo");

const router = express.Router();

router.get("/", (_req, res) => {
  res.json({ message: "PCB Defect Detection API Running" });
});

router.get("/model-info", (_req, res) => {
  res.json(getModelInfo());
});

router.get("/health", (_req, res) => {
  const info = getModelInfo();
  res.json({
    status: "healthy",
    model_loaded: true,
    version: "1.0",
    classes: Object.keys(info.classes).length,
  });
});

module.exports = router;
