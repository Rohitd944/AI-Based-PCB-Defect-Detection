const { getCv, copyMat } = require("../util/image");

const PROC_MAX_DIM = 2000;
const ORB_FEATURES = 5000;
const LOWE_RATIO = 0.75;
const RANSAC_REPROJ_PX = 4.0;
const MIN_GOOD_MATCHES = 30;
const MIN_INLIERS = 25;
const MIN_INLIER_RATIO = 0.30;
const MAX_REPROJ_ERROR = 4.0;
const MIN_SCALE = 0.30;
const MAX_SCALE = 3.50;
const MIN_COVERAGE = 0.55;
const MIN_QUAD_RATIO = 0.35;
const MAX_QUAD_RATIO = 3.0;

function resizeForProcessing(mat, maxDim = PROC_MAX_DIM) {
  const cv = getCvSync();
  const h = mat.rows;
  const w = mat.cols;
  if (Math.max(h, w) <= maxDim) return { mat: copyMat(mat), scale: 1.0 };
  const scale = maxDim / Math.max(h, w);
  const resized = new cv.Mat();
  cv.resize(
    mat,
    resized,
    new cv.Size(Math.max(1, Math.round(w * scale)), Math.max(1, Math.round(h * scale))),
    0,
    0,
    cv.INTER_AREA
  );
  return { mat: resized, scale };
}

// cv is resolved once via getCv() during startup; keep a synchronous handle.
let cvSync = null;
function initCv(cv) {
  cvSync = cv;
}
function getCvSync() {
  if (!cvSync) throw new Error("OpenCV runtime is not initialised");
  return cvSync;
}

function quadArea(points) {
  let sum = 0;
  for (let i = 0; i < points.length; i++) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[(i + 1) % points.length];
    sum += x1 * y2 - y1 * x2;
  }
  return 0.5 * Math.abs(sum);
}

function invert3x3(h) {
  const [a, b, c, d, e, f, g, h1, i] = h;
  const A = e * i - f * h1;
  const B = -(d * i - f * g);
  const C = d * h1 - e * g;
  const det = a * A + b * B + c * C;
  if (!det || !Number.isFinite(det)) return null;
  const invDet = 1 / det;
  return [
    A * invDet,
    -(b * i - c * h1) * invDet,
    (b * f - c * e) * invDet,
    B * invDet,
    (a * i - c * g) * invDet,
    -(a * f - c * d) * invDet,
    C * invDet,
    -(a * h1 - b * g) * invDet,
    (a * e - b * d) * invDet,
  ].map((v) => Number.isFinite(v) ? v : 0);
}

function transformPoints(points, H) {
  return points.map(([x, y]) => {
    const w = H[6] * x + H[7] * y + H[8];
    return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
  });
}

function createAlignment(overrides = {}) {
  return {
    quality: "failed",
    reason: "",
    aligned: null,
    validMask: null,
    homography: null,
    goodMatches: 0,
    inliers: 0,
    inlierRatio: 0,
    reprojectionError: 0,
    scale: 1,
    rotationDeg: 0,
    coverage: 0,
    quadAreaRatio: 0,
    refScale: 1,
    testScale: 1,
    refSize: { w: 0, h: 0 },
    warnings: [],
    ...overrides,
    get ok() {
      return this.quality === "good";
    },
    toDict() {
      return {
        quality: this.quality,
        trusted: this.ok,
        reason: this.reason,
        good_matches: this.goodMatches,
        inliers: this.inliers,
        inlier_ratio: Number(this.inlierRatio.toFixed(3)),
        reprojection_error: Number(this.reprojectionError.toFixed(2)),
        scale: Number(this.scale.toFixed(3)),
        rotation_deg: Number(this.rotationDeg.toFixed(2)),
        coverage: Number(this.coverage.toFixed(3)),
        reference_size: { width: this.refSize.w, height: this.refSize.h },
        warnings: [...this.warnings],
      };
    },
  };
}

/** Align testing onto reference's coordinate frame (ORB + Lowe + RANSAC). */
function alignImages(referenceBgr, testingBgr, maxDim = PROC_MAX_DIM) {
  const cv = getCvSync();
  const refRes = resizeForProcessing(referenceBgr, maxDim);
  const testRes = resizeForProcessing(testingBgr, maxDim);
  const ref = refRes.mat;
  const test = testRes.mat;
  const refW = ref.cols;
  const refH = ref.rows;

  const result = createAlignment({
    refScale: refRes.scale,
    testScale: testRes.scale,
    refSize: { w: refW, h: refH },
  });

  const refGray = new cv.Mat();
  const testGray = new cv.Mat();
  cv.cvtColor(ref, refGray, cv.COLOR_BGR2GRAY);
  cv.cvtColor(test, testGray, cv.COLOR_BGR2GRAY);

  if (refGray.total() === 0 || testGray.total() === 0) {
    result.reason = "Empty reference or testing image.";
    return result;
  }

  const orb = new cv.ORB(ORB_FEATURES);
  const kpRef = new cv.KeyPointVector();
  const kpTest = new cv.KeyPointVector();
  const descRef = new cv.Mat();
  const descTest = new cv.Mat();
  const emptyMask = new cv.Mat();
  orb.detectAndCompute(refGray, emptyMask, kpRef, descRef);
  orb.detectAndCompute(testGray, emptyMask, kpTest, descTest);
  emptyMask.delete();

  if (descRef.rows === 0 || descTest.rows === 0) {
    result.reason = "Not enough ORB texture in one of the images.";
    return result;
  }

  const matcher = new cv.BFMatcher(cv.NORM_HAMMING, false);
  const knn = new cv.DMatchVectorVector();
  matcher.knnMatch(descTest, descRef, knn, 2);

  const good = [];
  for (let i = 0; i < knn.size(); i++) {
    const pair = knn.get(i);
    if (pair.size() === 2) {
      const m = pair.get(0);
      const n = pair.get(1);
      if (m.distance < LOWE_RATIO * n.distance) good.push(m);
    }
  }
  result.goodMatches = good.length;

  if (good.length < MIN_GOOD_MATCHES) {
    result.reason = `Only ${good.length} reliable ORB matches (need ${MIN_GOOD_MATCHES}). The images may show different boards, a different angle, or too little overlap.`;
    return result;
  }

  const srcFlat = [];
  const dstFlat = [];
  for (const m of good) {
    const pTest = kpTest.get(m.queryIdx).pt;
    const pRef = kpRef.get(m.trainIdx).pt;
    srcFlat.push(pTest.x, pTest.y);
    dstFlat.push(pRef.x, pRef.y);
  }
  const src = cv.matFromArray(good.length, 1, cv.CV_32FC2, srcFlat);
  const dst = cv.matFromArray(good.length, 1, cv.CV_32FC2, dstFlat);
  const inlierMask = new cv.Mat();
  const homography = cv.findHomography(src, dst, cv.RANSAC, RANSAC_REPROJ_PX, inlierMask);

  if (!homography || homography.rows !== 3 || inlierMask.data.length === 0) {
    result.reason = "Homography estimation failed (RANSAC found no consistent transform).";
    src.delete();
    dst.delete();
    return result;
  }

  let inliers = 0;
  for (let i = 0; i < inlierMask.data.length; i++) {
    if (inlierMask.data[i]) inliers++;
  }
  result.homography = homography;
  result.inliers = inliers;
  result.inlierRatio = inliers / Math.max(good.length, 1);

  if (inliers) {
    const projected = new cv.Mat();
    cv.perspectiveTransform(src, projected, homography);
    let errSum = 0;
    for (let i = 0; i < inlierMask.data.length; i++) {
      if (!inlierMask.data[i]) continue;
      const dx = projected.data32F[i * 2] - dstFlat[i * 2];
      const dy = projected.data32F[i * 2 + 1] - dstFlat[i * 2 + 1];
      errSum += Math.hypot(dx, dy);
    }
    result.reprojectionError = errSum / inliers;
    projected.delete();
  }
  src.delete();
  dst.delete();

  // OpenCV.js findHomography returns a CV_64F matrix.
  const hArr = [];
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) hArr.push(homography.doubleAt(r, c));
  const hn = hArr[8] ? hArr.map((v) => v / hArr[8]) : hArr;
  const scaleX = Math.hypot(hn[0], hn[3]);
  const scaleY = Math.hypot(hn[1], hn[4]);
  result.scale = Math.sqrt(Math.max(scaleX * scaleY, 1e-9));
  result.rotationDeg = (Math.atan2(hn[3], hn[0]) * 180) / Math.PI;

  // Warped testing footprint coverage of the reference frame.
  const ones = new cv.Mat(testGray.rows, testGray.cols, cv.CV_8UC1, new cv.Scalar(1, 0, 0, 0));
  const valid = new cv.Mat();
  cv.warpPerspective(ones, valid, homography, new cv.Size(refW, refH), cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0));
  ones.delete();
  result.validMask = valid;
  let validCount = 0;
  for (let i = 0; i < valid.data.length; i++) if (valid.data[i]) validCount++;
  result.coverage = validCount / Math.max(valid.data.length, 1);

  const inv = invert3x3(hn);
  if (inv) {
    const testQuad = transformPoints(
      [[0, 0], [refW, 0], [refW, refH], [0, refH]],
      inv
    );
    result.quadAreaRatio = quadArea(testQuad) / Math.max(refW * refH, 1);
  }

  const aligned = new cv.Mat();
  cv.warpPerspective(
    test,
    aligned,
    homography,
    new cv.Size(refW, refH),
    cv.INTER_LINEAR,
    cv.BORDER_CONSTANT,
    new cv.Scalar(0, 0, 0, 0)
  );
  result.aligned = aligned;

  // Quality gate
  if (inliers < MIN_INLIERS || result.inlierRatio < MIN_INLIER_RATIO) {
    result.reason = `Reference alignment is not reliable (${inliers} inliers, ratio ${result.inlierRatio.toFixed(2)}). Use a photo of the same board.`;
    return result;
  }

  const warnings = [];
  if (result.reprojectionError > MAX_REPROJ_ERROR) {
    warnings.push(`high reprojection error (${result.reprojectionError.toFixed(1)}px)`);
  }
  if (result.scale < MIN_SCALE || result.scale > MAX_SCALE) {
    warnings.push(`strong scale mismatch (${result.scale.toFixed(2)}x). Test image may be a different crop.`);
  }
  if (result.coverage < MIN_COVERAGE) {
    warnings.push(`low overlap (${Math.round(result.coverage * 100)}% of reference frame)`);
  }
  if (result.quadAreaRatio < MIN_QUAD_RATIO || result.quadAreaRatio > MAX_QUAD_RATIO) {
    warnings.push("testing image covers an unusual portion of the reference frame");
  }

  if (warnings.length) {
    result.quality = "weak";
    result.reason = "Reference comparison is limited: " + warnings.join("; ") + ".";
    result.warnings = warnings;
  } else {
    result.quality = "good";
    result.reason = `Aligned with ${inliers} inliers (rotation ${result.rotationDeg >= 0 ? "+" : ""}${result.rotationDeg.toFixed(1)}, scale ${result.scale.toFixed(2)}x).`;
  }
  return result;
}

module.exports = { initCv, getCvSync, alignImages, resizeForProcessing };
