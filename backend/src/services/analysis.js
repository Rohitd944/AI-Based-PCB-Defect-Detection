const FAIL_CONFIDENCE_PERCENT = 50.0;

function formatDateTime(date) {
  const pad = (n) => String(n).padStart(2, "0");
  const stamp = `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const formatted = `${pad(date.getDate())} ${months[date.getMonth()]} ${date.getFullYear()}, ${pad(date.getHours() % 12 || 12)}:${pad(date.getMinutes())} ${date.getHours() >= 12 ? "PM" : "AM"}`;
  return { stamp, formatted };
}

function generateAnalysis(detections, filename) {
  const { stamp, formatted } = formatDateTime(new Date());
  const inspectionId = `PCB-${stamp}`;
  const total = detections.length;
  const confidences = detections.map((d) => d.confidence);
  const highest = total ? Number((Math.max(...confidences) * 100).toFixed(2)) : 0;
  const average = total
    ? Number(((confidences.reduce((a, b) => a + b, 0) / total) * 100).toFixed(2))
    : 0;

  const distribution = {};
  for (const det of detections) {
    distribution[det.type] = (distribution[det.type] || 0) + 1;
  }
  const highConfidenceDefect = highest > FAIL_CONFIDENCE_PERCENT;
  const status = total === 0 ? "PASS" : highConfidenceDefect || total > 10 ? "FAIL" : "MANUAL INSPECTION";

  let recommendation;
  if (status === "PASS") {
    recommendation = "PCB passed inspection. No manufacturing defects detected.";
  } else if (status === "FAIL" && highConfidenceDefect) {
    recommendation = `A high-confidence defect (${highest}%) was detected. Reject the PCB and review the manufacturing process.`;
  } else if (status === "FAIL") {
    recommendation = "PCB contains multiple defects. Reject the PCB and review the manufacturing process.";
  } else {
    recommendation = "PCB contains a moderate number of defects. Manual inspection is recommended.";
  }

  const observations = [
    `Total defects detected: ${total}`,
    `Highest confidence: ${highest}%`,
    `Average confidence: ${average}%`,
  ];
  const mostCommon = Object.keys(distribution).sort((a, b) => distribution[b] - distribution[a])[0];
  observations.push(mostCommon ? `Most common defect: ${mostCommon}` : "No defects detected");

  const isDefective = total > 0;
  return {
    inspection_id: inspectionId,
    timestamp: formatted,
    filename,
    total_defects: total,
    is_defective: isDefective,
    verdict: isDefective ? "DEFECTIVE" : "DEFECT-FREE (PASSED)",
    highest_confidence: highest,
    average_confidence: average,
    distribution,
    inspection_status: status,
    recommendation,
    observations,
  };
}

module.exports = { generateAnalysis };
