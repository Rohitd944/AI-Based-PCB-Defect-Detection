const path = require("path");
const express = require("express");
const cors = require("cors");
const config = require("./config");
const { getCv, ensureDirs } = require("./util/image");
const { initCv } = require("./services/alignment");
const { getSession } = require("./services/yolo");
const { ReferenceStore } = require("./services/reference_store");
const { initHistory } = require("./services/history");
const metaRoutes = require("./routes/meta");
const predictRoutes = require("./routes/predict");
const referenceRoutes = require("./routes/reference");
const hybridRoutes = require("./routes/hybrid");
const historyRoutes = require("./routes/history");

async function createApp() {
  const cv = await getCv();
  initCv(cv);
  await getSession();
  await initHistory();
  ensureDirs(config.RESULTS_DIR, config.UPLOADS_DIR, config.REFERENCES_DIR);

  const app = express();
  app.use(cors({ origin: config.ALLOWED_ORIGINS, credentials: true }));
  app.use(express.json());

  app.locals.referenceStore = new ReferenceStore(config.REFERENCES_DIR);

  app.use("/results", express.static(config.RESULTS_DIR));
  app.use("/references", express.static(config.REFERENCES_DIR));

  app.use(metaRoutes);
  app.use(predictRoutes);
  app.use(referenceRoutes);
  app.use(hybridRoutes);
  app.use(historyRoutes);

  app.use((err, _req, res, _next) => {
    const status = err.status || (err.code === "LIMIT_FILE_SIZE" ? 413 : 500);
    if (status >= 500) console.error(err);
    const message = status === 413 ? "Image is larger than 25 MB." : err.message || "Internal server error.";
    res.status(status).json({ detail: message });
  });

  return app;
}

module.exports = { createApp };
