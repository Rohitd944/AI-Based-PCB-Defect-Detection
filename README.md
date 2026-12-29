# PCB Defect Detection

I built this as a web app to check PCB photos for manufacturing defects. You upload a board image (or capture one with the webcam), the model marks the defects it finds, and you can download the marked image or a PDF report. There is also a comparison mode where you upload a known-good board with the test board, and the app checks whether each detection is an actual visible change.

## Screenshots

**Home**

![Home](screenshots/dashboard-home.png)

**Detection results**

![Detection results](screenshots/detection-results.png)

## What it does

- **Single image:** upload a JPG/PNG or use the camera, set the confidence with the slider (or the Sensitive / Balanced / Strict buttons), then click **Analyze PCB**.
- **Compare with a reference:** upload a known-good board and a testing board. The app aligns both images (ORB + RANSAC), compares them (SSIM + pixel difference), and gives a **PASS / FAIL / REVIEW** verdict.
- It looks for 6 defect types: Open Circuit, Short Circuit, Mouse Bite, Spur, Spurious Copper, Missing Hole.
- The result shows the annotated image, detection list with confidence scores, and a short summary, with options to download the image and a PDF report.
- Every inspection is logged at `GET /history`. By default it goes to a local file; if `MONGODB_URI` is set, it is stored in MongoDB instead.

## What I used

- **Frontend:** React, Vite, Axios, react-webcam, jsPDF
- **Backend:** Node.js, Express, ONNX Runtime (Node), OpenCV.js (WASM), Sharp, Mongoose (optional)
- **Model:** fine-tuned YOLOv8n (~0.89 mAP50), exported to `best.onnx` so the entire app runs on Node without Python at runtime

## Project layout

```
backend/
  src/
    server.js            Express entry point (port 8000)
    app.js               middleware, routes, startup
    config.js            paths, CORS origins, defect classes
    routes/              /predict, /reference, /inspect/hybrid, /history, /health
    services/            ONNX inference, NMS/annotation, ORB alignment, SSIM diff,
                         hybrid verdict, history
    util/                Sharp + OpenCV.js image helpers, upload validation
  models/best.onnx       exported YOLOv8n model
  package.json
frontend/                React + Vite UI
samples/                 sample PCB images to try
screenshots/             UI screenshots shown above
```

## Run it locally

```bash
cd backend && npm install && npm start
```

```bash
cd frontend && npm install && npm run dev
```

Then open `http://localhost:5173`. The API runs on `http://localhost:8000`. No Python or MongoDB setup is needed — `samples/` has two board images you can test with.

## Author

Rohit Deshmukh · [@Rohitd944](https://github.com/Rohitd944)
