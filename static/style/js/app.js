/* ================= GLOBAL ================= */
let stream = null;
let interval = null;
let isProcessingFrame = false;

let liveVideo, canvas, startBtn, stopBtn;

/* ================= INIT ================= */
window.addEventListener("DOMContentLoaded", () => {
  liveVideo = document.getElementById("liveVideo");
  canvas = document.getElementById("liveCanvas");
  startBtn = document.getElementById("startBtn");
  stopBtn = document.getElementById("stopBtn");

  /* 🔥 CONNECT BUTTONS */
  startBtn?.addEventListener("click", startLiveScan);
  stopBtn?.addEventListener("click", stopLiveScan);

  /* 🔥 MODE SWITCH */
  document.querySelectorAll(".mode").forEach(el => {
    el.addEventListener("click", (e) => {
      document.querySelectorAll(".mode").forEach(m => m.classList.remove("active"));
      el.classList.add("active");

      const type = el.getAttribute("data-type");
      selectUpload(type);
    });
  });

  setupUploadHandlers();
  setupAudioUI();
});

/* ================= LIVE SCAN ================= */
async function startLiveScan() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });

    liveVideo.srcObject = stream;
    await new Promise(r => liveVideo.onloadedmetadata = r);

    startBtn.classList.add("hidden");
    stopBtn.classList.remove("hidden");

    interval = setInterval(sendFrame, 1200);

  } catch (err) {
    console.error(err);
    alert("❌ Camera permission denied");
  }
}

function stopLiveScan() {
  stream?.getTracks().forEach(t => t.stop());
  stream = null;

  clearInterval(interval);
  interval = null;

  liveVideo.srcObject = null;

  startBtn.classList.remove("hidden");
  stopBtn.classList.add("hidden");
}

/* ================= SEND FRAME ================= */
async function sendFrame() {
  if (isProcessingFrame || liveVideo.readyState < 2) return;

  isProcessingFrame = true;

  const ctx = canvas.getContext("2d");
  canvas.width = 320;
  canvas.height = 240;

  ctx.drawImage(liveVideo, 0, 0, canvas.width, canvas.height);

  const frame = canvas.toDataURL("image/jpeg", 0.7);

  try {
    const res = await fetch("/api/analyze/realtime", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frame })
    });

    const data = await res.json();
    renderResult(data, true);

  } catch (err) {
    console.error("Realtime error:", err);
  }

  isProcessingFrame = false;
}

/* ================= UPLOAD ================= */
function selectUpload(type) {
  const audioControls = document.getElementById("audioControls");

  if (type === "image") {
    audioControls.classList.add("hidden");
    document.getElementById("imageInput").click();
  }
  else if (type === "video") {
    audioControls.classList.add("hidden");
    document.getElementById("videoInput").click();
  }
  else {
    audioControls.classList.remove("hidden");
    document.getElementById("audioInput").click();
  }
}

/* ================= FILE HANDLERS ================= */
function setupUploadHandlers() {
  ["image","video","audio"].forEach(type => {
    document.getElementById(type+"Input")?.addEventListener("change", e => {
      if (e.target.files[0]) {
        analyzeFile(e.target.files[0], type);
      }
    });
  });
}

/* ================= AUDIO ================= */
let mediaRecorder = null;
let audioChunks = [];
let audioStream = null;

function setupAudioUI() {
  const recordBtn = document.getElementById("recordBtn");
  const stopBtnRec = document.getElementById("stopRecordBtn");

  if (!recordBtn || !stopBtnRec) return;

  recordBtn.onclick = async () => {
    try {
      audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });

      audioChunks = [];
      mediaRecorder = new MediaRecorder(audioStream);

      mediaRecorder.start();

      mediaRecorder.ondataavailable = e => {
        if (e.data.size > 0) audioChunks.push(e.data);
      };

      mediaRecorder.onstop = () => {
        const blob = new Blob(audioChunks, { type: "audio/webm" });
        const file = new File([blob], "recording.webm");

        analyzeFile(file, "audio");
      };

      recordBtn.classList.add("hidden");
      stopBtnRec.classList.remove("hidden");

    } catch (err) {
      console.error(err);
      alert("❌ Microphone permission denied");
    }
  };

  stopBtnRec.onclick = () => {
    mediaRecorder?.stop();
    audioStream?.getTracks().forEach(t => t.stop());

    stopBtnRec.classList.add("hidden");
    recordBtn.classList.remove("hidden");
  };
}

/* ================= ANALYSIS ================= */
let isUploading = false;

async function analyzeFile(file, type) {
  if (isUploading) return;
  isUploading = true;

  document.getElementById("analyzingState").classList.remove("hidden");

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(`/api/analyze/${type}`, {
      method: "POST",
      body: formData
    });

    if (!res.ok) throw new Error("Server error");

    const data = await res.json();
    renderResult(data, false);

  } catch (err) {
    console.error(err);
    alert("❌ Analysis failed");
  }

  document.getElementById("analyzingState").classList.add("hidden");
  isUploading = false;
}

/* ================= RENDER RESULT ================= */
function renderResult(data, live=false) {
  document.getElementById("resultsSection").classList.remove("hidden");

  const title = document.getElementById("verdictTitle");
  const conf = data.confidence || 0;

  if (data.is_deepfake) {
    title.innerText = live ? "LIVE: FAKE ⚠️" : "FAKE ⚠️";
    title.style.color = "#ff4560";
  } else {
    title.innerText = live ? "LIVE: REAL ✅" : "REAL ✅";
    title.style.color = "#00ff88";
  }

  document.getElementById("confidenceVal").innerText = conf + "%";

  const bar = document.getElementById("confidenceFill");
  bar.style.width = conf + "%";
  bar.style.background = data.is_deepfake ? "#ff4560" : "#00ff88";

  document.getElementById("facesVal").innerText = data.faces_detected ?? "-";
  document.getElementById("manipulationVal").innerText = data.manipulation_score ?? "-";
  document.getElementById("timeVal").innerText = data.processing_time ? data.processing_time + "s" : "-";

  const steps = document.getElementById("stepsList");
  steps.innerHTML = "";

  (data.analysis_steps || []).forEach(s => {
    const li = document.createElement("li");
    li.innerText = "✔ " + s;
    steps.appendChild(li);
  });
}