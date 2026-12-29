# PCB Defect Detection

AI-powered PCB quality inspection. Upload a board photo (or capture one with the camera) and a fine-tuned YOLOv8n model finds manufacturing defects, draws bounding boxes, and exports an annotated image plus a PDF report. A hybrid mode compares a testing board with a known-good reference to confirm each defect.

## Screenshots

| Home | 
|---|
| ![Home](screenshots/dashboard-home.png) | 
| Detection results |
|---|
| ![Detection results](screenshots/detection-results.png) |

## What it does

- **Single Image (YOLO)** — upload JPG/JPEG/PNG or use the webcam; adjust confidence with Sensitive / Balanced / Strict presets, then click **Analyze PCB**.
- **Reference Compare (HYBRID)** — upload a known-good board and a testing board; ORB/RANSAC alignment + SSIM difference verify each YOLO detection and return a **PASS / FAIL / REVIEW** verdict.
- Detects six classes: Open Circuit, Short Circuit, Mouse Bite, Spur, Spurious Copper, Missing Hole.
- Shows an annotated image, detection list, confidence scores and summary, with PDF report and image download.
- Every inspection is saved to the history log (`GET /history`), backed by MongoDB when `MONGODB_URI` is set and a local JSON log otherwise.

## Tech stack

- **Frontend:** React + Vite, Axios, react-webcam, jsPDF
- **Backend:** Node.js, Express, MongoDB (optional), ONNX Runtime Node, OpenCV.js (WASM), Sharp
- **Model:** fine-tuned YOLOv8n (~0.89 mAP50 on the PCB Defects dataset), exported to `best.onnx` for fast CPU inference with no Python runtime needed

## Project structure

```
backend/
  src/
    server.js            Express entry point (port 8000)
    app.js               middleware, routes, startup
    config.js            paths, CORS origins, defect classes
    routes/              /predict, /reference, /inspect/hybrid, /history, /health
    services/            ONNX inference, NMS/annotation, ORB alignment, SSIM diff, hybrid verdict, history
    util/                Sharp + OpenCV.js image helpers, upload validation
  models/best.onnx       exported YOLOv8n model
  package.json
frontend/                React + Vite UI
samples/                 sample PCB images for testing
screenshots/             UI screenshots shown above
```

## Run locally

```bash
cd backend && npm install && npm start
```

```bash
cd frontend && npm install && npm run dev
```

Open `http://localhost:5173`. The API runs on `http://localhost:8000` — no Python or MongoDB setup is required. To persist inspection history in MongoDB instead of the local log, set `MONGODB_URI` before starting the backend.

## Author

Rohit Deshmukh · [@Rohitd944](https://github.com/Rohitd944)
