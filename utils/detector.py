import cv2
import numpy as np
import base64
from tensorflow.keras.models import load_model


class DeepfakeDetector:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        # 🔥 Load audio CNN model (optional)
        try:
            self.audio_model = load_model("models/audio_model.h5")
            print("✅ Audio CNN model loaded")
        except Exception:
            self.audio_model = None
            print("⚠️ Audio model not found → fallback mode")

    # ================= MAIN =================
    def analyze(self, path, media_type):
        if media_type == "image":
            return self._analyze_image(path)

        elif media_type == "video":
            return self._analyze_video(path)

        elif media_type == "audio":
            return self._analyze_audio(path)

        else:
            return self._safe_response()

    # ================= AUDIO =================
    def _analyze_audio(self, spec_path: str):
        img = cv2.imread(spec_path)

        if img is None:
            return self._safe_response()

        # fallback if model not available
        if self.audio_model is None:
            metrics = self._extract_image_metrics(img)
            score = self._compute_score(metrics)
            return self._format_response(score, faces=0)

        try:
            img = cv2.resize(img, (128, 128)) / 255.0
            img = np.expand_dims(img, axis=0)

            prediction = self.audio_model.predict(img, verbose=0)[0]
            fake_prob = float(prediction[1])

            return self._format_response(fake_prob, faces=0)

        except Exception:
            return self._safe_response()

    # ================= IMAGE =================
    def _analyze_image(self, path: str):
        img = cv2.imread(path)

        if img is None:
            return self._safe_response()

        faces = self._get_faces(img)

        region = img
        if len(faces) > 0:
            x, y, w, h = faces[0]
            region = img[y:y+h, x:x+w]

        metrics = self._extract_image_metrics(region)
        score = self._compute_score(metrics)

        return self._format_response(score, faces=len(faces), metrics=metrics)

    # ================= VIDEO =================
    def _analyze_video(self, path: str):
        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            return self._safe_response()

        scores = []
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # 🔥 process every 5th frame (faster)
            if frame_count % 5 != 0:
                continue

            faces = self._get_faces(frame)
            if len(faces) == 0:
                continue

            x, y, w, h = faces[0]
            face = frame[y:y+h, x:x+w]

            metrics = self._extract_image_metrics(face)
            score = self._compute_score(metrics)
            scores.append(score)

        cap.release()

        if not scores:
            return self._safe_response()

        avg = float(np.mean(scores))

        return {
            "is_deepfake": avg > 0.45,
            "confidence": round(avg * 100, 2),
            "authenticity_score": round((1 - avg) * 100, 2),
            "faces_detected": len(scores),
            "metrics": {}
        }

    # ================= REALTIME =================
    def analyze_base64_frame(self, frame_b64: str):
        try:
            img_data = base64.b64decode(frame_b64.split(",")[-1])
            np_arr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if frame is None:
                return self._safe_response()

        except Exception:
            return self._safe_response()

        faces = self._get_faces(frame)

        if len(faces) == 0:
            return self._safe_response()

        x, y, w, h = faces[0]
        face = frame[y:y+h, x:x+w]

        metrics = self._extract_image_metrics(face)
        score = self._compute_score(metrics)

        return self._format_response(score, faces=len(faces))

    # ================= FACE DETECTION =================
    def _get_faces(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        return faces if len(faces) > 0 else []

    # ================= METRICS =================
    def _extract_image_metrics(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        noise = np.std(gray - cv2.GaussianBlur(gray, (5, 5), 0))
        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.sum(edges > 0) / edges.size

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        color_variance = np.var(hsv[:, :, 1])

        return {
            "sharpness": float(sharpness),
            "noise": float(noise),
            "edge_density": float(edge_density),
            "color_variance": float(color_variance)
        }

    # ================= SCORE =================
    def _compute_score(self, m):
        score = 0

        if m["sharpness"] < 70:
            score += 0.30
        elif m["sharpness"] < 120:
            score += 0.15

        if m["noise"] < 2.5:
            score += 0.25
        elif m["noise"] < 4:
            score += 0.10

        if m["edge_density"] < 0.06:
            score += 0.20

        if m["color_variance"] < 250:
            score += 0.20

        return max(0.01, min(0.99, score))

    # ================= RESPONSE =================
    def _format_response(self, score, faces=0, metrics=None):
        return {
            "is_deepfake": score > 0.45,
            "confidence": round(score * 100, 2),
            "authenticity_score": round((1 - score) * 100, 2),
            "faces_detected": faces,
            "metrics": metrics if metrics else {}
        }

    def _safe_response(self):
        return {
            "is_deepfake": False,
            "confidence": 0,
            "authenticity_score": 100,
            "faces_detected": 0,
            "metrics": {}
        }