import "./style.css";

import {
  FaceLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "@mediapipe/tasks-vision";

// ============================================================
// PAGE
// ============================================================

document.querySelector("#app").innerHTML = `
  <div class="app">

    <video id="camera" autoplay playsinline></video>

    <canvas id="overlay"></canvas>

    <div class="hud">

      <div class="title">
        CONFIDENCE BOOSTER
      </div>

      <div class="status">
        AI INITIALIZING...
      </div>

      <div class="stats">

        <div class="stat-title">
          FACE TRACKING
        </div>

        <div class="meter">
          <div id="confidence-fill"></div>
        </div>

        <div class="confidence-value">
          <span id="confidence-value">0</span>%
        </div>

      </div>

    </div>

    <div class="scan-line"></div>

    <div class="corner top-left"></div>
    <div class="corner top-right"></div>
    <div class="corner bottom-left"></div>
    <div class="corner bottom-right"></div>

  </div>
`;

// ============================================================
// ELEMENTS
// ============================================================

const camera = document.querySelector("#camera");
const overlay = document.querySelector("#overlay");
const ctx = overlay.getContext("2d");

const status = document.querySelector(".status");

const confidenceFill = document.querySelector("#confidence-fill");

const confidenceValue = document.querySelector("#confidence-value");

// ============================================================
// MEDIAPIPE
// ============================================================

let faceLandmarker = null;

let lastVideoTime = -1;

// Smooth confidence
let displayedConfidence = 0;

// Previous face position
let previousCenter = null;

// Previous face size
let previousSize = null;

// ============================================================
// CREATE FACE LANDMARKER
// ============================================================

async function setupFaceLandmarker() {
  const vision = await FilesetResolver.forVisionTasks("/wasm");

  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "/models/face_landmarker.task",

      delegate: "CPU",
    },

    runningMode: "VIDEO",

    numFaces: 1,

    minFaceDetectionConfidence: 0.5,

    minFacePresenceConfidence: 0.5,

    minTrackingConfidence: 0.5,

    outputFaceBlendshapes: true,

    outputFacialTransformationMatrixes: true,
  });
}

// ============================================================
// CAMERA
// ============================================================

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: {
        ideal: 1280,
      },

      height: {
        ideal: 720,
      },

      facingMode: "user",
    },

    audio: false,
  });

  camera.srcObject = stream;

  await new Promise((resolve) => {
    camera.onloadeddata = resolve;
  });

  overlay.width = camera.videoWidth;
  overlay.height = camera.videoHeight;

  status.textContent = "CAMERA ONLINE";
}

// ============================================================
// CALCULATE FACE BOX
// ============================================================

function getFaceMetrics(landmarks) {
  let minX = 1;
  let minY = 1;

  let maxX = 0;
  let maxY = 0;

  for (const point of landmarks) {
    minX = Math.min(minX, point.x);
    minY = Math.min(minY, point.y);

    maxX = Math.max(maxX, point.x);
    maxY = Math.max(maxY, point.y);
  }

  const width = maxX - minX;
  const height = maxY - minY;

  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;

  return {
    width,
    height,
    centerX,
    centerY,
  };
}

// ============================================================
// CALCULATE TRACKING QUALITY
// ============================================================

function calculateConfidence(results, landmarks) {
  if (!landmarks) {
    return 0;
  }

  const metrics = getFaceMetrics(landmarks);

  let score = 0;

  // ----------------------------------------------------------
  // 1. FACE DETECTED
  // ----------------------------------------------------------

  score += 40;

  // ----------------------------------------------------------
  // 2. FACE SIZE
  // ----------------------------------------------------------

  // Very tiny faces get a lower score.
  // Medium/large faces get a higher score.

  const faceArea = metrics.width * metrics.height;

  if (faceArea > 0.18) {
    score += 20;
  } else if (faceArea > 0.1) {
    score += 15;
  } else if (faceArea > 0.05) {
    score += 8;
  }

  // ----------------------------------------------------------
  // 3. FACE CENTERING
  // ----------------------------------------------------------

  const distanceFromCenter = Math.sqrt(
    Math.pow(metrics.centerX - 0.5, 2) + Math.pow(metrics.centerY - 0.5, 2),
  );

  if (distanceFromCenter < 0.12) {
    score += 15;
  } else if (distanceFromCenter < 0.22) {
    score += 10;
  } else if (distanceFromCenter < 0.35) {
    score += 5;
  }

  // ----------------------------------------------------------
  // 4. BLENDSHAPES
  // ----------------------------------------------------------

  if (results.faceBlendshapes && results.faceBlendshapes.length > 0) {
    score += 10;
  }

  // ----------------------------------------------------------
  // 5. TRANSFORMATION MATRIX
  // ----------------------------------------------------------

  if (
    results.facialTransformationMatrixes &&
    results.facialTransformationMatrixes.length > 0
  ) {
    score += 10;
  }

  // ----------------------------------------------------------
  // 6. TRACKING STABILITY
  // ----------------------------------------------------------

  if (previousCenter && previousSize) {
    const movement = Math.sqrt(
      Math.pow(metrics.centerX - previousCenter.x, 2) +
        Math.pow(metrics.centerY - previousCenter.y, 2),
    );

    const sizeChange = Math.abs(metrics.width - previousSize);

    // Small movement = stable tracking
    if (movement < 0.015) {
      score += 5;
    } else if (movement < 0.04) {
      score += 3;
    }

    // Stable face size
    if (sizeChange < 0.02) {
      score += 5;
    } else if (sizeChange < 0.06) {
      score += 3;
    }
  }

  previousCenter = {
    x: metrics.centerX,
    y: metrics.centerY,
  };

  previousSize = metrics.width;

  return Math.min(100, Math.round(score));
}

// ============================================================
// DRAW FACE TRACKING
// ============================================================

function drawFaceMesh(landmarks) {
  const drawingUtils = new DrawingUtils(ctx);

  // ----------------------------------------------------------
  // FACE OUTLINE
  // ----------------------------------------------------------

  drawingUtils.drawConnectors(
    landmarks,

    FaceLandmarker.FACE_LANDMARKS_FACE_OVAL,

    {
      color: "#00ff88",
      lineWidth: 3,
    },
  );

  // ----------------------------------------------------------
  // LEFT EYE
  // ----------------------------------------------------------

  drawingUtils.drawConnectors(
    landmarks,

    FaceLandmarker.FACE_LANDMARKS_LEFT_EYE,

    {
      color: "#00ff88",
      lineWidth: 2,
    },
  );

  // ----------------------------------------------------------
  // RIGHT EYE
  // ----------------------------------------------------------

  drawingUtils.drawConnectors(
    landmarks,

    FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,

    {
      color: "#00ff88",
      lineWidth: 2,
    },
  );

  // ----------------------------------------------------------
  // EYEBROWS
  // ----------------------------------------------------------

  drawingUtils.drawConnectors(
    landmarks,

    FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW,

    {
      color: "#00ff88",
      lineWidth: 2,
    },
  );

  drawingUtils.drawConnectors(
    landmarks,

    FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW,

    {
      color: "#00ff88",
      lineWidth: 2,
    },
  );

  // ==========================================================
  // FUTURISTIC NETWORK
  // ==========================================================

  const structure = [
    // forehead
    [10, 338],
    [338, 297],
    [297, 332],

    // left face
    [10, 109],
    [109, 67],
    [67, 103],
    [103, 54],
    [54, 132],

    // right face
    [332, 284],
    [284, 251],
    [251, 389],
    [389, 356],
    [356, 454],

    // cheeks
    [33, 1],
    [263, 1],

    // nose
    [1, 168],
    [168, 197],
    [197, 195],
    [195, 5],
    [5, 4],

    // eyes → nose
    [33, 168],
    [263, 168],

    // nose → mouth
    [4, 13],
    [4, 14],

    // mouth
    [61, 13],
    [13, 291],
    [61, 291],

    // jaw
    [132, 234],
    [234, 172],
    [172, 150],
    [150, 152],
    [152, 176],
    [176, 149],
    [149, 58],
  ];

  // ----------------------------------------------------------
  // DRAW NETWORK
  // ----------------------------------------------------------

  ctx.strokeStyle = "#ffffff";

  ctx.lineWidth = 1.5;

  ctx.shadowColor = "#00ff88";

  ctx.shadowBlur = 6;

  for (const [a, b] of structure) {
    const p1 = landmarks[a];
    const p2 = landmarks[b];

    if (!p1 || !p2) continue;

    ctx.beginPath();

    ctx.moveTo(p1.x * overlay.width, p1.y * overlay.height);

    ctx.lineTo(p2.x * overlay.width, p2.y * overlay.height);

    ctx.stroke();
  }

  // ==========================================================
  // IMPORTANT LANDMARKS
  // ==========================================================

  const points = [
    // face
    10, 338, 297, 332, 284, 251, 389, 356, 454,

    234, 132, 54, 103, 67, 109,

    172, 150, 152, 176, 149,

    // eyes
    33, 159, 145, 133,

    263, 386, 374, 362,

    // nose
    168, 197, 195, 5, 4, 1,

    // mouth
    61, 13, 291, 14,
  ];

  // ----------------------------------------------------------
  // DRAW POINTS
  // ----------------------------------------------------------

  ctx.fillStyle = "#ffffff";

  ctx.shadowColor = "#00ff88";

  ctx.shadowBlur = 10;

  for (const index of points) {
    const p = landmarks[index];

    if (!p) continue;

    const x = p.x * overlay.width;

    const y = p.y * overlay.height;

    ctx.beginPath();

    ctx.arc(x, y, 3, 0, Math.PI * 2);

    ctx.fill();
  }

  ctx.shadowBlur = 0;
}

// ============================================================
// SMOOTH CONFIDENCE
// ============================================================

function updateConfidence(target) {
  // Smooth animation instead of jumping
  displayedConfidence += (target - displayedConfidence) * 0.12;

  const value = Math.round(displayedConfidence);

  confidenceFill.style.width = `${value}%`;

  confidenceValue.textContent = value;
}

// ============================================================
// FACE DETECTION LOOP
// ============================================================

function detectFaces() {
  if (!faceLandmarker) {
    requestAnimationFrame(detectFaces);

    return;
  }

  if (camera.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    requestAnimationFrame(detectFaces);

    return;
  }

  if (camera.currentTime !== lastVideoTime) {
    lastVideoTime = camera.currentTime;

    const results = faceLandmarker.detectForVideo(camera, performance.now());

    ctx.clearRect(0, 0, overlay.width, overlay.height);

    // ========================================================
    // FACE FOUND
    // ========================================================

    if (results.faceLandmarks && results.faceLandmarks.length > 0) {
      const landmarks = results.faceLandmarks[0];

      // Draw futuristic tracking
      drawFaceMesh(landmarks);

      // Calculate actual heuristic quality
      const targetConfidence = calculateConfidence(results, landmarks);

      updateConfidence(targetConfidence);

      // Status
      if (targetConfidence >= 85) {
        status.textContent = "FACE TRACKED";
      } else if (targetConfidence >= 60) {
        status.textContent = "TRACKING...";
      } else {
        status.textContent = "WEAK TRACKING";
      }
    }

    // ========================================================
    // NO FACE
    // ========================================================
    else {
      previousCenter = null;
      previousSize = null;

      updateConfidence(0);

      status.textContent = "SEARCHING...";
    }
  }

  requestAnimationFrame(detectFaces);
}

// ============================================================
// START
// ============================================================

async function start() {
  try {
    status.textContent = "LOADING AI...";

    await setupFaceLandmarker();

    status.textContent = "STARTING CAMERA...";

    await startCamera();

    status.textContent = "FACE TRACKING ONLINE";

    detectFaces();
  } catch (error) {
    console.error("FACE LANDMARKER ERROR:", error);

    status.textContent = "AI INITIALIZATION FAILED";

    confidenceFill.style.width = "0%";

    confidenceValue.textContent = "0";
  }
}

start();
