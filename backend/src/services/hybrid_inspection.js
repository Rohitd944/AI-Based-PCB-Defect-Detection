const path = require("path");
const crypto = require("crypto");
const config = require("../config");
const { loadMat, saveMat, copyMat, cvTextSize } = require("../util/image");
const { getCvSync, alignImages, resizeForProcessing } = require("./alignment");
const { computeDifference } = require("./diff_detection");
const { predictRaw } = require("./yolo");
const { filterTinyBoxes, nmsMerge, BOX_COLORS } = require("./postprocess");

const HYBRID_VERSION = "1.0";
const CONFIRM_REGION_COVERAGE = 0.35;
const CONFIRM_MIN_SEVERITY = 8.0;
const ANOMALY_MIN_SEVERITY = 12.0;
const ANOMALY_BORDER_MIN_SEVERITY = 25.0;
const ANOMALY_MAX_AREA_RATIO = 0.05;

const _DANGER = [92, 98, 255];
const _WARNING = [90, 184, 231];
const _SUCCESS = [145, 211, 101];
const _ACCENT = [79, 255, 215];
const _MUTED = [168, 173, 167];
const _REGION_COLOR = [92, 98, 255];

function mapBbox(bbox, homography, testScale, refW, refH) {
  const cv = getCvSync();
  const [x1, y1, x2, y2] = bbox.map((v) => v * testScale);
  const corners = cv.matFromArray(4, 1, cv.CV_32FC2, [x1, y1, x2, y1, x2, y2, x1, y2]);
  const mapped = new cv.Mat();
  cv.perspectiveTransform(corners, mapped, homography);
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < 4; i++) {
    minX = Math.min(minX, mapped.data32F[i * 2]);
    minY = Math.min(minY, mapped.data32F[i * 2 + 1]);
    maxX = Math.max(maxX, mapped.data32F[i * 2]);
    maxY = Math.max(maxY, mapped.data32F[i * 2 + 1]);
  }
  corners.delete();
  mapped.delete();
  return [
    Math.max(0, Math.min(Math.floor(minX), refW - 1)),
    Math.max(0, Math.min(Math.floor(minY), refH - 1)),
    Math.max(1, Math.min(Math.ceil(maxX), refW)),
    Math.max(1, Math.min(Math.ceil(maxY), refH)),
  ];
}

function intersection(a, b) {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return iw * ih;
}

function regionCoverage(box, region) {
  const inter = intersection(box, region.bbox);
  return inter <= 0 ? 0 : inter / Math.max(region.area, 1);
}

function locationPct(bbox, width, height) {
  const cx = (bbox[0] + bbox[2]) / 2;
  const cy = (bbox[1] + bbox[3]) / 2;
  return {
    x: Number(((100 * cx) / Math.max(width, 1)).toFixed(1)),
    y: Number(((100 * cy) / Math.max(height, 1)).toFixed(1)),
    center: [Math.round(cx), Math.round(cy)],
  };
}

function fuse(detections, diff, alignment, testingW, testingH) {
  const refW = alignment.refSize.w;
  const refH = alignment.refSize.h;
  const trusted = alignment.ok;

  for (let index = 0; index < detections.length; index++) {
    const det = detections[index];
    det.original_bbox = [...det.bbox];
    det.processed_bbox = det.bbox.map((v) => Math.round(v * alignment.testScale));
    det.location = locationPct(det.bbox, testingW, testingH);
    det.reference_difference = null;
    det.box_mean_difference = null;
    det.box_max_difference = null;
    det.matched_regions = 0;
    det.verification = "not_compared";

    if (!diff || !alignment.homography) {
      det.verification = "unverified";
      continue;
    }

    const mapped = mapBbox(det.bbox, alignment.homography, alignment.testScale, refW, refH);
    det.aligned_bbox = mapped;

    const [x1, y1, x2, y2] = mapped;
    if (diff.diffMap) {
      let sum = 0;
      let count = 0;
      let max = 0;
      for (let y = y1; y < y2; y++) {
        for (let x = x1; x < x2; x++) {
          const v = diff.diffMap.ucharAt(y, x);
          sum += v;
          if (v > max) max = v;
          count++;
        }
      }
      if (count) {
        det.box_mean_difference = Number((sum / count).toFixed(2));
        det.box_max_difference = max;
      }
    }

    const matched = diff.regions.filter((r) => regionCoverage(mapped, r) >= CONFIRM_REGION_COVERAGE);
    det.matched_regions = matched.length;
    for (const region of matched) {
      region.matched = true;
      if (region.matchedDetection === null) region.matchedDetection = index;
    }

    if (matched.length) {
      const bestSeverity = Math.max(...matched.map((r) => r.severity));
      det.reference_difference = Number(bestSeverity.toFixed(1));
      if (bestSeverity >= CONFIRM_MIN_SEVERITY) {
        det.verification = "confirmed";
        continue;
      }
    }
    det.verification = trusted ? "rejected" : "unverified";
  }
  return detections;
}

function collectAnomalies(diff, referenceArea) {
  if (!diff) return [];
  const maxArea = ANOMALY_MAX_AREA_RATIO * referenceArea;
  return diff.regions.filter((r) => {
    if (r.matched || r.area > maxArea) return false;
    const minimum = r.touchesBorder ? ANOMALY_BORDER_MIN_SEVERITY : ANOMALY_MIN_SEVERITY;
    return r.severity >= minimum;
  });
}

function verdictOf(detections, anomalies, diff, alignment) {
  const confirmed = detections.filter((d) => d.verification === "confirmed");
  const rejected = detections.filter((d) => d.verification === "rejected");

  if (alignment.quality === "failed") {
    return ["REVIEW", "Reference comparison unavailable. " + alignment.reason, "low"];
  }
  if (alignment.quality === "weak") {
    let reason = alignment.reason;
    if (confirmed.length) {
      reason += ` ${confirmed.length} YOLO detection(s) also differ from the reference, but alignment is not reliable enough for an automatic verdict.`;
    }
    return ["REVIEW", reason, "medium"];
  }
  if (confirmed.length) {
    return ["FAIL", `${confirmed.length} defect(s) confirmed by reference comparison.`, "high"];
  }
  if (diff && diff.changedPixelPct > 2.0) {
    return ["REVIEW", "Most of the board changed at once; this looks like a lighting, exposure or alignment problem rather than a localised defect.", "medium"];
  }
  if (anomalies.length) {
    return ["REVIEW", `${anomalies.length} structural difference(s) found without a matching YOLO defect. Manual review required.`, "medium"];
  }
  if (rejected.length) {
    return ["PASS", `Testing PCB matches the reference. ${rejected.length} YOLO candidate(s) were rejected because the reference shows no structural change at those locations.`, "high"];
  }
  return ["PASS", "Testing PCB matches the reference within tolerance.", "high"];
}

function fontScale(width) {
  return Math.max(0.45, Math.min(1.0, width / 1600.0));
}

function drawRegions(image, regions) {
  const cv = getCvSync();
  const w = image.cols;
  const color = new cv.Scalar(..._REGION_COLOR, 0);
  for (let i = 0; i < Math.min(regions.length, 30); i++) {
    const r = regions[i];
    const [x1, y1, x2, y2] = r.bbox;
    const label = `diff ${Math.round(r.severity)}`;
    const scale = fontScale(w) * 0.8;
    const { width: tw, height: th } = cvTextSize(label, scale, 1);
    const ly1 = Math.max(0, y1 - th - 6);
    cv.rectangle(image, new cv.Point(x1, y1), new cv.Point(x2, y2), color, 2, cv.LINE_AA);
    cv.rectangle(image, new cv.Point(x1, ly1), new cv.Point(Math.min(w, x1 + tw + 6), y1), color, -1, cv.LINE_AA);
    cv.putText(image, label, new cv.Point(x1 + 3, y1 - 4), cv.FONT_HERSHEY_SIMPLEX, scale, new cv.Scalar(0, 0, 0, 0), 1, cv.LINE_AA);
  }
}

function drawDetections(image, detections, bboxKey = "aligned_bbox") {
  const cv = getCvSync();
  const w = image.cols;
  const scale = fontScale(w);
  const thickness = Math.max(1, Math.round(w / 900));
  for (const det of detections) {
    const bbox = det[bboxKey] || det.original_bbox || det.bbox;
    const [x1, y1, x2, y2] = bbox;
    const verified = det.verification;
    const rgb = verified === "rejected" ? _MUTED : BOX_COLORS[det.type] || [0, 165, 255];
    const color = new cv.Scalar(...rgb, 0);

    let label = `${det.type} ${Math.round(det.confidence * 100)}%`;
    if (verified === "confirmed" && det.reference_difference !== null) {
      label += ` | diff ${Math.round(det.reference_difference)}`;
    } else if (verified === "rejected") {
      label += " | rejected";
    } else if (verified === "unverified") {
      label += " | unverified";
    }
    const { width: tw, height: th } = cvTextSize(label, scale, thickness);
    const ly1 = Math.max(0, y1 - th - 6);
    cv.rectangle(image, new cv.Point(x1, y1), new cv.Point(x2, y2), color, thickness, cv.LINE_AA);
    cv.rectangle(image, new cv.Point(x1, ly1), new cv.Point(Math.min(w, x1 + tw + 8), y1), color, -1, cv.LINE_AA);
    cv.putText(image, label, new cv.Point(x1 + 4, y1 - 4), cv.FONT_HERSHEY_SIMPLEX, scale, new cv.Scalar(0, 0, 0, 0), thickness, cv.LINE_AA);
  }
}

function drawVerdictBanner(image, verdict, reason) {
  const cv = getCvSync();
  const w = image.cols;
  const barH = Math.max(44, Math.round(w * 0.032));
  const color = { PASS: _SUCCESS, FAIL: _DANGER, REVIEW: _WARNING }[verdict] || _ACCENT;
  cv.rectangle(image, new cv.Point(0, 0), new cv.Point(w, barH), new cv.Scalar(...color, 0), -1, cv.LINE_AA);

  const scale = Math.max(0.7, Math.min(1.4, w / 1100));
  cv.putText(image, `HYBRID INSPECTION: ${verdict}`, new cv.Point(14, Math.round(barH * 0.68)), cv.FONT_HERSHEY_SIMPLEX, scale, new cv.Scalar(0, 0, 0, 0), Math.max(2, Math.round(scale * 2)), cv.LINE_AA);
  const short = reason.length <= 78 ? reason : reason.slice(0, 75) + "...";
  const textScale = Math.max(0.4, scale * 0.55);
  const { width: tw } = cvTextSize(short, textScale, 1);
  if (tw < w - 28) {
    cv.putText(image, short, new cv.Point(16, barH - Math.max(6, Math.round(barH * 0.14))), cv.FONT_HERSHEY_SIMPLEX, textScale, new cv.Scalar(0, 0, 0, 0), 1, cv.LINE_AA);
  }
  return image;
}

function comparisonCanvas(refProc, aligned, diff) {
  const cv = getCvSync();
  const h = Math.min(refProc.rows, aligned.rows);
  let left = refProc;
  let right = aligned;
  if (left.rows !== h) {
    const resized = new cv.Mat();
    cv.resize(left, resized, new cv.Size(Math.round((left.cols * h) / left.rows), h));
    left = resized;
  }
  if (right.rows !== h) {
    const resized = new cv.Mat();
    cv.resize(right, resized, new cv.Size(Math.round((right.cols * h) / right.rows), h));
    right = resized;
  }

  const gap = 6;
  const bodyW = left.cols + gap + right.cols;
  const body = new cv.Mat(h, bodyW, cv.CV_8UC3, new cv.Scalar(12, 12, 12, 0));
  left.copyTo(body.colRange(0, left.cols));
  right.copyTo(body.colRange(left.cols + gap, bodyW));

  const header = 38;
  const footer = 30;
  const canvas = new cv.Mat(h + header + footer, bodyW, cv.CV_8UC3, new cv.Scalar(10, 10, 10, 0));
  body.copyTo(canvas.rowRange(header, header + h));

  const font = Math.max(0.45, Math.min(0.8, canvas.cols / 1600));
  const accent = new cv.Scalar(207, 255, 79, 0);
  cv.putText(canvas, "REFERENCE (known good)", new cv.Point(10, 25), cv.FONT_HERSHEY_SIMPLEX, font, accent, 1, cv.LINE_AA);
  cv.putText(canvas, "TESTING (aligned)", new cv.Point(left.cols + gap + 10, 25), cv.FONT_HERSHEY_SIMPLEX, font, accent, 1, cv.LINE_AA);

  const summary = diff
    ? `SSIM ${diff.ssim.toFixed(3)}  ·  difference score ${diff.differenceScore.toFixed(0)}/100  ·  changed ${diff.changedPixelPct.toFixed(2)}%  ·  ${diff.regions.length} region(s)`
    : "Diff unavailable — reference alignment failed";
  cv.putText(canvas, summary, new cv.Point(10, canvas.rows - 10), cv.FONT_HERSHEY_SIMPLEX, font * 0.9, new cv.Scalar(200, 210, 200, 0), 1, cv.LINE_AA);

  body.delete();
  if (left !== refProc) left.delete();
  if (right !== aligned) right.delete();
  return canvas;
}

function unavailableOverlay(image, message) {
  const cv = getCvSync();
  const out = copyMat(image);
  const h = out.rows;
  const w = out.cols;
  const overlay = copyMat(out);
  cv.rectangle(overlay, new cv.Point(0, Math.floor(h / 2 - 45)), new cv.Point(w, Math.floor(h / 2 + 45)), new cv.Scalar(10, 12, 12, 0), -1, cv.LINE_AA);
  cv.addWeighted(overlay, 0.75, out, 0.25, 0, out);
  const font = Math.max(0.5, Math.min(1.0, w / 900));
  const { width: tw, height: th } = cvTextSize(message, font, 2);
  cv.putText(out, message, new cv.Point(Math.max(10, Math.floor((w - tw) / 2)), Math.floor(h / 2 + th / 2)), cv.FONT_HERSHEY_SIMPLEX, font, new cv.Scalar(..._WARNING, 0), 2, cv.LINE_AA);
  overlay.delete();
  return out;
}

function formatTimestamp(date) {
  const pad = (n) => String(n).padStart(2, "0");
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  return `${pad(date.getDate())} ${months[date.getMonth()]} ${date.getFullYear()}, ${pad(date.getHours() % 12 || 12)}:${pad(date.getMinutes())} ${date.getHours() >= 12 ? "PM" : "AM"}`;
}

async function runHybridInspection(testingPath, referenceEntry, confidence = 0.25, iou = 0.40, diffThreshold = 18.0) {
  const cv = getCvSync();
  const testingBgr = await loadMat(testingPath);
  const origH = testingBgr.rows;
  const origW = testingBgr.cols;

  // 1) YOLO detections (same post-processing as /predict)
  const raw = await predictRaw(testingBgr, confidence);
  const filtered = filterTinyBoxes(raw, origW, origH);
  const detections = nmsMerge(filtered, iou);
  const yoloAnnotated = await require("./postprocess").annotate(testingBgr, detections);
  const inspectionToken = crypto.randomBytes(4).toString("hex");
  const yoloResultPath = path.join(config.RESULTS_DIR, `${crypto.randomBytes(4).toString("hex")}_${path.basename(testingPath, path.extname(testingPath))}_result.jpg`);
  await saveMat(yoloAnnotated, yoloResultPath, 95);
  yoloAnnotated.delete();

  // 2) ORB + RANSAC alignment
  const alignment = alignImages(referenceEntry.image, testingBgr);
  let refProc = resizeForProcessing(referenceEntry.image).mat;
  if (alignment.aligned && (refProc.rows !== alignment.aligned.rows || refProc.cols !== alignment.aligned.cols)) {
    const resized = new cv.Mat();
    cv.resize(refProc, resized, new cv.Size(alignment.aligned.cols, alignment.aligned.rows), 0, 0, cv.INTER_AREA);
    refProc.delete();
    refProc = resized;
  }

  // 3) Reference difference
  let diff = null;
  if (alignment.aligned && alignment.validMask && alignment.quality !== "failed") {
    diff = computeDifference(refProc, alignment.aligned, alignment.validMask, Math.max(6.0, diffThreshold));
  }

  // 4) Verification engine
  const fused = fuse(detections, diff, alignment, origW, origH);
  const anomalies = collectAnomalies(diff, alignment.refSize.w * alignment.refSize.h);
  const [verdict, verdictReason, confidenceLevel] = verdictOf(fused, anomalies, diff, alignment);

  // 5) Output images
  const now = new Date();
  const stamp = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, "0")}${String(now.getDate()).padStart(2, "0")}-${String(now.getHours()).padStart(2, "0")}${String(now.getMinutes()).padStart(2, "0")}${String(now.getSeconds()).padStart(2, "0")}`;
  const inspectionId = `PCB-HY-${stamp}-${inspectionToken}`;

  let annotated;
  let comparison;
  let heatmap;
  let alignedOutput;

  if (alignment.aligned && alignment.homography) {
    annotated = copyMat(alignment.aligned);
    if (diff) drawRegions(annotated, diff.regions);
    drawDetections(annotated, fused, "aligned_bbox");
    drawVerdictBanner(annotated, verdict, verdictReason);

    comparison = comparisonCanvas(refProc, alignment.aligned, diff);
    if (diff && diff.heatmap) {
      heatmap = copyMat(diff.heatmap);
      drawVerdictBanner(heatmap, verdict, verdictReason);
    } else {
      heatmap = unavailableOverlay(alignment.aligned, "Difference heatmap unavailable");
    }
    alignedOutput = copyMat(alignment.aligned);
  } else {
    const testProc = resizeForProcessing(testingBgr).mat;
    annotated = copyMat(testProc);
    drawDetections(annotated, fused, "processed_bbox");
    drawVerdictBanner(annotated, verdict, verdictReason);
    comparison = comparisonCanvas(refProc, testProc, null);
    heatmap = unavailableOverlay(testProc, "Reference alignment failed");
    alignedOutput = testProc;
  }

  const images = {};
  for (const [key, mat] of [["annotated", annotated], ["comparison", comparison], ["heatmap", heatmap], ["aligned", alignedOutput]]) {
    const outPath = path.join(config.RESULTS_DIR, `hybrid_${inspectionId}_${key}.jpg`);
    await saveMat(mat, outPath, 92);
    images[key] = outPath;
    mat.delete();
  }
  images.yolo_result = yoloResultPath;

  const confirmed = fused.filter((d) => d.verification === "confirmed").length;
  const rejected = fused.filter((d) => d.verification === "rejected").length;
  const unverified = fused.filter((d) => d.verification === "unverified").length;

  const response = {
    status: "success",
    hybrid_version: HYBRID_VERSION,
    inspection_id: inspectionId,
    timestamp: formatTimestamp(now),
    verdict,
    verdict_reason: verdictReason,
    confidence_level: confidenceLevel,
    reference: { ...referenceEntry.meta },
    testing: { filename: path.basename(testingPath), width: origW, height: origH },
    alignment: alignment.toDict(),
    diff: diff ? diff.toDict() : null,
    detections: fused,
    anomalies: anomalies.map((r) => ({
      bbox: r.bbox.map(Math.round),
      area: r.area,
      mean_diff: Number(r.meanDiff.toFixed(2)),
      max_diff: r.maxDiff,
      severity: Number(r.severity.toFixed(1)),
      ssim: Number(r.ssim.toFixed(4)),
      centroid: r.centroid.map(Math.round),
      touches_border: r.touchesBorder,
      matched: r.matched,
    })),
    summary: {
      total_detections: fused.length,
      confirmed,
      rejected,
      unverified,
      anomalies: anomalies.length,
      reference_regions: diff ? diff.regions.length : 0,
    },
    parameters: {
      confidence: Number(confidence.toFixed(3)),
      iou: Number(iou.toFixed(3)),
      diff_threshold: Number(diffThreshold.toFixed(1)),
    },
    images,
  };

  testingBgr.delete();
  refProc.delete();
  return response;
}

module.exports = { runHybridInspection };
