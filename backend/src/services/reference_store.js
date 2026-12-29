const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const { getCvSync } = require("./alignment");
const { loadMat, saveMat, copyMat } = require("../util/image");

class ReferenceStore {
  constructor(directory, maxCached = 8) {
    this.directory = directory;
    this.maxCached = maxCached;
    this.cache = new Map(); // insertion-ordered LRU
    fs.mkdirSync(directory, { recursive: true });
  }

  async save(bgr, filename, name = null) {
    const cv = getCvSync();
    const refId = crypto.randomBytes(5).toString("hex");
    const imagePath = path.join(this.directory, `${refId}.jpg`);
    const metaPath = path.join(this.directory, `${refId}.json`);

    const gray = new cv.Mat();
    cv.cvtColor(bgr, gray, cv.COLOR_BGR2GRAY);
    const keypoints = new cv.KeyPointVector();
    const descriptors = new cv.Mat();
    const orb = new cv.ORB(5000);
    orb.detectAndCompute(gray, new cv.Mat(), keypoints, descriptors);

    const meta = {
      reference_id: refId,
      filename,
      name: name || filename,
      width: bgr.cols,
      height: bgr.rows,
      keypoints: keypoints.size(),
      created_at: new Date().toISOString().replace(/\.\d{3}Z$/, ""),
    };
    fs.writeFileSync(metaPath, JSON.stringify(meta, null, 2), "utf-8");

    const entry = { meta, image: copyMat(bgr), gray, keypoints, descriptors, path: imagePath };
    await saveMat(bgr, imagePath, 94);
    this._put(refId, entry);
    return meta;
  }

  async get(referenceId) {
    if (!referenceId) return null;
    referenceId = referenceId.trim();
    if (!/^[a-f0-9]+$/i.test(referenceId)) return null;
    if (this.cache.has(referenceId)) {
      const entry = this.cache.get(referenceId);
      this.cache.delete(referenceId);
      this.cache.set(referenceId, entry);
      return entry;
    }

    const imagePath = path.join(this.directory, `${referenceId}.jpg`);
    const metaPath = path.join(this.directory, `${referenceId}.json`);
    if (!fs.existsSync(imagePath)) return null;

    const bgr = await loadMat(imagePath);
    let meta = {};
    if (fs.existsSync(metaPath)) {
      try {
        meta = JSON.parse(fs.readFileSync(metaPath, "utf-8"));
      } catch {
        meta = {};
      }
    }
    meta.reference_id = meta.reference_id || referenceId;
    meta.filename = meta.filename || `${referenceId}.jpg`;
    meta.name = meta.name || meta.filename;
    meta.width = meta.width || bgr.cols;
    meta.height = meta.height || bgr.rows;

    const cv = getCvSync();
    const gray = new cv.Mat();
    cv.cvtColor(bgr, gray, cv.COLOR_BGR2GRAY);
    const keypoints = new cv.KeyPointVector();
    const descriptors = new cv.Mat();
    new cv.ORB(5000).detectAndCompute(gray, new cv.Mat(), keypoints, descriptors);
    meta.keypoints = keypoints.size();

    const entry = { meta, image: bgr, gray, keypoints, descriptors, path: imagePath };
    this._put(referenceId, entry);
    return entry;
  }

  async latest() {
    const files = fs.readdirSync(this.directory)
      .filter((f) => f.endsWith(".json"))
      .map((f) => ({ file: f, mtime: fs.statSync(path.join(this.directory, f)).mtimeMs }))
      .sort((a, b) => b.mtime - a.mtime);
    for (const { file } of files) {
      const entry = await this.get(path.basename(file, ".json"));
      if (entry) return entry;
    }
    return null;
  }

  list(limit = 20) {
    return fs.readdirSync(this.directory)
      .filter((f) => f.endsWith(".json"))
      .map((file) => {
        try {
          const meta = JSON.parse(fs.readFileSync(path.join(this.directory, file), "utf-8"));
          meta.reference_id = path.basename(file, ".json");
          meta.image_filename = `${meta.reference_id}.jpg`;
          return meta;
        } catch {
          return null;
        }
      })
      .filter(Boolean)
      .sort((a, b) => (b.created_at || "").localeCompare(a.created_at || ""))
      .slice(0, limit);
  }

  _put(refId, entry) {
    if (this.cache.has(refId)) this._dispose(this.cache.get(refId));
    this.cache.set(refId, entry);
    while (this.cache.size > this.maxCached) {
      const oldestKey = this.cache.keys().next().value;
      this._dispose(this.cache.get(oldestKey));
      this.cache.delete(oldestKey);
    }
  }

  _dispose(entry) {
    if (!entry) return;
    entry.image.delete();
    entry.gray.delete();
    entry.keypoints.delete();
    entry.descriptors.delete();
  }
}

module.exports = { ReferenceStore };
