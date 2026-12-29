const { getCv, copyMat, cvTextSize } = require("../util/image");

const PER_CLASS_CONF = {
  "Open Circuit": 0.30,
  "Short Circuit": 0.35,
  "Mouse Bite": 0.40,
  "Spur": 0.40,
  "Spurious Copper": 0.35,
  "Missing Hole": 0.30,
};

const BOX_COLORS = {
  "Open Circuit": [30, 100, 255],
  "Short Circuit": [0, 0, 230],
  "Mouse Bite": [180, 50, 220],
  "Spur": [0, 200, 120],
  "Spurious Copper": [0, 215, 255],
  "Missing Hole": [255, 140, 0],
};

function filterTinyBoxes(boxes, imageW, imageH, minAreaRatio = 0.00005, maxAreaRatio = 0.015) {
  const imageArea = imageW * imageH;
  return boxes.filter((item) => {
    const [x1, y1, x2, y2] = item.bbox;
    const bw = x2 - x1;
    const bh = y2 - y1;
    const boxArea = bw * bh;
    if (boxArea < imageArea * minAreaRatio || boxArea > imageArea * maxAreaRatio) return false;
    if (bw < 4 || bh < 4) return false;
    if (Math.max(bw, bh) / Math.max(Math.min(bw, bh), 1) > 6) return false;
    if (item.confidence < (PER_CLASS_CONF[item.type] ?? 0.25)) return false;
    return true;
  });
}

function iou(a, b) {
  const [ax1, ay1, ax2, ay2] = a;
  const [bx1, by1, bx2, by2] = b;
  const iw = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
  const ih = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = (ax2 - ax1) * (ay2 - ay1);
  const areaB = (bx2 - bx1) * (by2 - by1);
  return inter / (areaA + areaB - inter);
}

function nmsMerge(detections, iouThreshold = 0.40, perClassCap = 5, totalCap = 12) {
  const ordered = [...detections].sort((a, b) => b.confidence - a.confidence);
  const kept = [];
  const counts = {};

  for (const cand of ordered) {
    const duplicate = kept.some((k) => {
      const thresh = cand.type === k.type ? iouThreshold : Math.min(0.9, iouThreshold + 0.3);
      return iou(cand.bbox, k.bbox) > thresh;
    });
    if (duplicate) continue;
    const count = counts[cand.type] || 0;
    if (count >= perClassCap) continue;
    if (kept.length >= totalCap) break;
    counts[cand.type] = count + 1;
    kept.push(cand);
  }
  kept.sort((a, b) => a.bbox[1] - b.bbox[1] || a.bbox[0] - b.bbox[0]);
  return kept;
}

/** Draw only the post-processed detections onto a copy of the BGR image. */
async function annotate(bgr, detections) {
  const cv = await getCv();
  const out = copyMat(bgr);
  const imageW = out.cols;
  const imageH = out.rows;

  for (const det of detections) {
    let [x1, y1, x2, y2] = det.bbox;
    x1 = Math.max(0, Math.min(x1, imageW - 1));
    y1 = Math.max(0, Math.min(y1, imageH - 1));
    x2 = Math.max(0, Math.min(x2, imageW));
    y2 = Math.max(0, Math.min(y2, imageH));

    const color = new cv.Scalar(...(BOX_COLORS[det.type] || [0, 165, 255]));
    const label = `${det.type} ${det.confidence.toFixed(2)}`;
    const { width: tw, height: th } = cvTextSize(label, 0.5, 1);
    const ly1 = Math.max(0, y1 - th - 6);

    cv.rectangle(out, new cv.Point(x1, y1), new cv.Point(x2, y2), color, 2, cv.LINE_AA);
    cv.rectangle(
      out,
      new cv.Point(x1, ly1),
      new cv.Point(Math.min(imageW, x1 + tw + 6), y1),
      color,
      -1,
      cv.LINE_AA
    );
    cv.putText(
      out,
      label,
      new cv.Point(x1 + 3, y1 - 4),
      cv.FONT_HERSHEY_SIMPLEX,
      0.5,
      new cv.Scalar(0, 0, 0, 0),
      1,
      cv.LINE_AA
    );
  }
  return out;
}

module.exports = { PER_CLASS_CONF, BOX_COLORS, filterTinyBoxes, nmsMerge, annotate };
