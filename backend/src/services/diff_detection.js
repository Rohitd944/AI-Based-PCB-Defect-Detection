const { getCvSync } = require("./alignment");
const { copyMat, cvTextSize } = require("../util/image");

const DEFAULT_THRESHOLD = 18.0;
const MIN_AREA_RATIO = 0.00002;
const MAX_REGION_AREA_RATIO = 0.20;

const _REGION = [92, 98, 255];

function computeSsimMap(a, b) {
  const cv = getCvSync();
  const fa = new cv.Mat();
  const fb = new cv.Mat();
  a.convertTo(fa, cv.CV_32F);
  b.convertTo(fb, cv.CV_32F);

  const c1 = (0.01 * 255.0) ** 2;
  const c2 = (0.03 * 255.0) ** 2;
  const kernel = new cv.Size(11, 11);

  const muA = new cv.Mat();
  const muB = new cv.Mat();
  cv.GaussianBlur(fa, muA, kernel, 1.5);
  cv.GaussianBlur(fb, muB, kernel, 1.5);

  const muASq = new cv.Mat();
  const muBSq = new cv.Mat();
  const muAB = new cv.Mat();
  cv.multiply(muA, muA, muASq);
  cv.multiply(muB, muB, muBSq);
  cv.multiply(muA, muB, muAB);

  const aSq = new cv.Mat();
  const bSq = new cv.Mat();
  const ab = new cv.Mat();
  cv.multiply(fa, fa, aSq);
  cv.multiply(fb, fb, bSq);
  cv.multiply(fa, fb, ab);

  const sigA = new cv.Mat();
  const sigB = new cv.Mat();
  const sigAB = new cv.Mat();
  cv.GaussianBlur(aSq, sigA, kernel, 1.5);
  cv.GaussianBlur(bSq, sigB, kernel, 1.5);
  cv.GaussianBlur(ab, sigAB, kernel, 1.5);
  cv.subtract(sigA, muASq, sigA);
  cv.subtract(sigB, muBSq, sigB);
  cv.subtract(sigAB, muAB, sigAB);

  const num1 = new cv.Mat();
  const num2 = new cv.Mat();
  const den1 = new cv.Mat();
  const den2 = new cv.Mat();
  cv.add(muAB, muAB, num1);
  cv.add(num1, new cv.Mat(muAB.rows, muAB.cols, cv.CV_32F, new cv.Scalar(c1)), num1);
  cv.add(sigAB, sigAB, num2);
  cv.add(num2, new cv.Mat(sigAB.rows, sigAB.cols, cv.CV_32F, new cv.Scalar(c2)), num2);
  cv.add(muASq, muBSq, den1);
  cv.add(den1, new cv.Mat(den1.rows, den1.cols, cv.CV_32F, new cv.Scalar(c1)), den1);
  cv.add(sigA, sigB, den2);
  cv.add(den2, new cv.Mat(den2.rows, den2.cols, cv.CV_32F, new cv.Scalar(c2)), den2);

  const num = new cv.Mat();
  const den = new cv.Mat();
  const ssim = new cv.Mat();
  cv.multiply(num1, num2, num);
  cv.multiply(den1, den2, den);
  cv.divide(num, den, ssim);

  [fa, fb, muA, muB, muASq, muBSq, muAB, aSq, bSq, ab, sigA, sigB, sigAB, num1, num2, den1, den2, num, den].forEach((m) => m.delete());
  return ssim;
}

function normaliseExposure(gray, refGray, valid) {
  const cv = getCvSync();
  const n = gray.data.length;
  let srcSum = 0;
  let srcSq = 0;
  let refSum = 0;
  let refSq = 0;
  let count = 0;
  const gd = gray.data;
  const rd = refGray.data;
  const vd = valid.data;
  for (let i = 0; i < n; i++) {
    if (!vd[i]) continue;
    const s = gd[i];
    const r = rd[i];
    srcSum += s;
    srcSq += s * s;
    refSum += r;
    refSq += r * r;
    count++;
  }
  if (!count) return copyMat(gray);

  const srcMean = srcSum / count;
  const srcStd = Math.sqrt(Math.max(0, srcSq / count - srcMean * srcMean));
  const refMean = refSum / count;
  const refStd = Math.sqrt(Math.max(0, refSq / count - refMean * refMean));
  const gain = srcStd < 1e-6 ? 0 : refStd / srcStd;

  const out = new cv.Mat(gray.rows, gray.cols, cv.CV_8UC1);
  for (let i = 0; i < n; i++) {
    const val = srcStd < 1e-6 ? gd[i] - srcMean + refMean : (gd[i] - srcMean) * gain + refMean;
    out.data[i] = Math.max(0, Math.min(255, Math.round(val)));
  }
  return out;
}

function toDictRegion(r) {
  return {
    bbox: r.bbox.map(Math.round),
    area: r.area,
    mean_diff: Number(r.meanDiff.toFixed(2)),
    max_diff: r.maxDiff,
    severity: Number(r.severity.toFixed(1)),
    ssim: Number(r.ssim.toFixed(4)),
    centroid: r.centroid.map(Math.round),
    touches_border: r.touchesBorder,
    matched: r.matched,
  };
}

function render(referenceBgr, alignedBgr, diff, mask, regions, threshold) {
  const cv = getCvSync();
  const h = alignedBgr.rows;
  const w = alignedBgr.cols;

  const scale = 255.0 / Math.max(threshold * 4.0, 60.0);
  const heatSrc = new cv.Mat();
  diff.convertTo(heatSrc, cv.CV_32F, scale);
  cv.convertScaleAbs(heatSrc, heatSrc);
  const heatBlur = new cv.Mat();
  cv.GaussianBlur(heatSrc, heatBlur, new cv.Size(5, 5), 0);
  const heatColor = new cv.Mat();
  cv.applyColorMap(heatBlur, heatColor, cv.COLORMAP_JET);

  const heatStrong = new cv.Mat();
  const heatWeak = new cv.Mat();
  cv.addWeighted(alignedBgr, 0.62, heatColor, 0.38, 0, heatStrong);
  cv.addWeighted(alignedBgr, 0.85, heatColor, 0.15, 0, heatWeak);

  const mask255 = new cv.Mat();
  cv.convertScaleAbs(mask, mask255, 255, 0);
  const heatmap = copyMat(heatStrong);
  heatWeak.copyTo(heatmap, mask255);

  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();
  const maskCopy = copyMat(mask);
  cv.findContours(maskCopy, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
  cv.drawContours(heatmap, contours, -1, new cv.Scalar(255, 255, 255, 0), 1, cv.LINE_AA);

  const overlay = copyMat(alignedBgr);
  cv.drawContours(overlay, contours, -1, new cv.Scalar(..._REGION, 0), 2, cv.LINE_AA);

  const fontScale = Math.max(0.45, Math.min(0.9, w / 1800.0));
  const thickness = Math.max(1, Math.round(w / 900.0));
  const color = new cv.Scalar(..._REGION, 0);
  for (let i = 0; i < Math.min(regions.length, 25); i++) {
    const r = regions[i];
    const [x1, y1, x2, y2] = r.bbox;
    const label = `d${i + 1} ${Math.round(r.severity)}`;
    const { width: tw, height: th } = cvTextSize(label, fontScale, thickness);
    const ly1 = Math.max(0, y1 - th - 6);
    cv.rectangle(overlay, new cv.Point(x1, y1), new cv.Point(x2, y2), color, thickness, cv.LINE_AA);
    cv.rectangle(overlay, new cv.Point(x1, ly1), new cv.Point(Math.min(w, x1 + tw + 6), y1), color, -1, cv.LINE_AA);
    cv.putText(overlay, label, new cv.Point(x1 + 3, y1 - 4), cv.FONT_HERSHEY_SIMPLEX, fontScale, new cv.Scalar(0, 0, 0, 0), thickness, cv.LINE_AA);
  }

  [heatSrc, heatBlur, heatColor, heatStrong, heatWeak, mask255, maskCopy, hierarchy, contours].forEach((m) => m.delete());
  return { heatmap, overlay };
}

/** Compare the aligned testing image against the reference. */
function computeDifference(referenceBgr, alignedBgr, validMask, threshold = DEFAULT_THRESHOLD, blur = 3) {
  const cv = getCvSync();
  const result = {
    ssim: 1.0,
    differenceScore: 0,
    changedPixelPct: 0,
    threshold,
    regions: [],
    diffMap: null,
    diffMask: null,
    heatmap: null,
    overlay: null,
    validPixels: 0,
    reason: "",
    toDict() {
      return {
        ssim: Number(this.ssim.toFixed(4)),
        difference_score: Number(this.differenceScore.toFixed(1)),
        changed_pixel_pct: Number(this.changedPixelPct.toFixed(3)),
        threshold: Number(this.threshold.toFixed(1)),
        region_count: this.regions.length,
        regions: this.regions.map(toDictRegion),
        reason: this.reason,
      };
    },
  };

  if (!validMask || validMask.data.length === 0 || !validMask.data.some((v) => v)) {
    result.reason = "No overlapping pixels between reference and testing image.";
    return result;
  }

  const valid = validMask;
  const refGray = new cv.Mat();
  const testGray = new cv.Mat();
  cv.cvtColor(referenceBgr, refGray, cv.COLOR_BGR2GRAY);
  cv.cvtColor(alignedBgr, testGray, cv.COLOR_BGR2GRAY);
  const testNorm = normaliseExposure(testGray, refGray, valid);

  const kernel = new cv.Size(Math.max(1, blur), Math.max(1, blur));
  const refBlur = new cv.Mat();
  const testBlur = new cv.Mat();
  cv.GaussianBlur(refGray, refBlur, kernel, 0);
  cv.GaussianBlur(testNorm, testBlur, kernel, 0);

  const diff = new cv.Mat();
  cv.absdiff(testBlur, refBlur, diff);
  cv.bitwise_and(diff, diff, diff, valid);

  const ssimMap = computeSsimMap(testBlur, refBlur);
  const ssd = ssimMap.data32F;
  const vd = valid.data;
  let ssimSum = 0;
  let validPixels = 0;
  for (let i = 0; i < vd.length; i++) {
    if (!vd[i]) continue;
    ssimSum += Math.max(-1, Math.min(1, ssd[i]));
    validPixels++;
  }
  result.ssim = validPixels ? ssimSum / validPixels : 1.0;

  const rawMask = new cv.Mat();
  cv.compare(diff, new cv.Mat(diff.rows, diff.cols, cv.CV_8UC1, new cv.Scalar(threshold)), rawMask, cv.CMP_GT);
  cv.bitwise_and(rawMask, rawMask, rawMask, valid);

  const k3 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3));
  const k7 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(7, 7));
  const mask = new cv.Mat();
  cv.morphologyEx(rawMask, mask, cv.MORPH_OPEN, k3);
  cv.morphologyEx(mask, mask, cv.MORPH_CLOSE, k7);
  cv.bitwise_and(mask, mask, mask, valid);

  result.diffMap = diff;
  result.diffMask = mask;
  result.validPixels = validPixels;
  let maskSum = 0;
  for (let i = 0; i < mask.data.length; i++) maskSum += mask.data[i] ? 1 : 0;
  result.changedPixelPct = (100.0 * maskSum) / Math.max(validPixels, 1);

  if (maskSum === 0) {
    result.reason = "No structural difference above tolerance.";
    const rendered = render(referenceBgr, alignedBgr, diff, mask, [], threshold);
    result.heatmap = rendered.heatmap;
    result.overlay = rendered.overlay;
    return result;
  }

  const labels = new cv.Mat();
  const stats = new cv.Mat();
  const centroids = new cv.Mat();
  const count = cv.connectedComponentsWithStats(mask, labels, stats, centroids, 8, cv.CV_32S);

  // Single pass for per-component average diff and SSIM.
  const compSum = new Float64Array(count);
  const compSsim = new Float64Array(count);
  const compCount = new Int32Array(count);
  const dd = diff.data;
  const ld = labels.data32S;
  for (let i = 0; i < ld.length; i++) {
    const label = ld[i];
    if (label === 0 || label >= count) continue;
    compSum[label] += dd[i];
    compSsim[label] += Math.max(-1, Math.min(1, ssd[i]));
    compCount[label]++;
  }

  const refArea = referenceBgr.rows * referenceBgr.cols;
  const minArea = Math.max(30, Math.floor(MIN_AREA_RATIO * refArea));
  const maxArea = Math.floor(MAX_REGION_AREA_RATIO * refArea);
  const regions = [];

  for (let idx = 1; idx < count; idx++) {
    const area = stats.intAt(idx, cv.CC_STAT_AREA);
    if (area < minArea || area > maxArea) continue;
    const x = stats.intAt(idx, cv.CC_STAT_LEFT);
    const y = stats.intAt(idx, cv.CC_STAT_TOP);
    const w = stats.intAt(idx, cv.CC_STAT_WIDTH);
    const h = stats.intAt(idx, cv.CC_STAT_HEIGHT);
    const x2 = Math.min(referenceBgr.cols, x + w);
    const y2 = Math.min(referenceBgr.rows, y + h);
    const n = Math.max(1, compCount[idx]);
    const meanDiff = compSum[idx] / n;
    let maxDiff = 0;
    for (let i = 0; i < ld.length; i++) if (ld[i] === idx && dd[i] > maxDiff) maxDiff = dd[i];
    const regionSsim = compSsim[idx] / n;
    const severity = Math.min(100.0, (meanDiff / 255.0) * 100.0 * 1.6);
    const touchesBorder = x <= 2 || y <= 2 || x2 >= referenceBgr.cols - 2 || y2 >= referenceBgr.rows - 2;

    regions.push({
      bbox: [x, y, x2, y2],
      area,
      meanDiff,
      maxDiff,
      severity,
      ssim: regionSsim,
      centroid: [Math.round(centroids.doubleAt(idx, 0)), Math.round(centroids.doubleAt(idx, 1))],
      touchesBorder,
      matched: false,
      matchedDetection: null,
    });
  }
  regions.sort((a, b) => b.severity - a.severity || b.area - a.area);
  result.regions = regions;

  if (regions.length) {
    const maxSeverity = Math.max(...regions.map((r) => r.severity));
    result.differenceScore = Math.min(100.0, maxSeverity + Math.min(20.0, result.changedPixelPct * 8.0));
    result.reason = `${regions.length} structural difference(s) above tolerance (SSIM ${result.ssim.toFixed(3)}).`;
  } else {
    result.differenceScore = 0;
    result.reason = "Differences exist but are below the minimum defect area.";
  }

  const rendered = render(referenceBgr, alignedBgr, diff, mask, regions, threshold);
  result.heatmap = rendered.heatmap;
  result.overlay = rendered.overlay;
  return result;
}

module.exports = { computeDifference, DEFAULT_THRESHOLD };
