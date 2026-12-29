const express = require("express");
const { upload, validateImage } = require("../util/upload");
const { decodeUpload } = require("../util/image");
const config = require("../config");

const router = express.Router();

function publicUrl(req, referenceId) {
  return `${req.protocol}://${req.get("host")}/references/${referenceId}.jpg`;
}

router.post("/reference", upload.single("file"), async (req, res) => {
  validateImage(req.file);
  const bgr = await decodeUpload(req.file.buffer);
  try {
    const meta = await req.app.locals.referenceStore.save(bgr, req.file.originalname, req.body.name || null);
    res.json({ status: "success", ...meta, image_url: publicUrl(req, meta.reference_id) });
  } finally {
    bgr.delete();
  }
});

router.get("/reference", (req, res) => {
  const limit = Math.max(1, Math.min(100, Number(req.query.limit) || 20));
  const references = req.app.locals.referenceStore.list(limit).map((meta) => ({
    ...meta,
    image_url: publicUrl(req, meta.reference_id),
  }));
  res.json({ status: "success", references });
});

router.get("/reference/latest", async (req, res) => {
  const entry = await req.app.locals.referenceStore.latest();
  if (!entry) {
    return res.status(404).json({ detail: "No reference image has been saved yet." });
  }
  res.json({ status: "success", ...entry.meta, image_url: publicUrl(req, entry.meta.reference_id) });
});

router.get("/reference/:referenceId", async (req, res) => {
  const entry = await req.app.locals.referenceStore.get(req.params.referenceId);
  if (!entry) {
    return res.status(404).json({ detail: "Reference image not found." });
  }
  res.json({ status: "success", ...entry.meta, image_url: publicUrl(req, entry.meta.reference_id) });
});

module.exports = router;
