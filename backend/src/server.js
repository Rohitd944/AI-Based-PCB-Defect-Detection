const { createApp } = require("./app");

const PORT = Number(process.env.PORT) || 8000;

createApp()
  .then((app) => {
    app.listen(PORT, () => {
      console.log(`PCB Defect Detection API running on http://localhost:${PORT}`);
    });
  })
  .catch((err) => {
    console.error("Failed to start server:", err);
    process.exit(1);
  });
