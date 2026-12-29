const express = require("express");
const { listInspections, historyBackend } = require("../services/history");

const router = express.Router();

router.get("/history", async (req, res) => {
  const limit = Math.max(1, Math.min(100, Number(req.query.limit) || 20));
  const inspections = await listInspections(limit);
  res.json({ status: "success", storage: historyBackend(), inspections });
});

module.exports = router;
