from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os, uuid, time
from werkzeug.utils import secure_filename
from utils.detector import DeepfakeDetector

# AUDIO PROCESSING
import librosa
import numpy as np
import matplotlib.pyplot as plt

app = Flask(__name__)
CORS(app)

# ================= CONFIG =================
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    'image': {'png', 'jpg', 'jpeg', 'webp', 'bmp'},
    'video': {'mp4', 'avi', 'mov', 'mkv', 'webm'},
    'audio': {'mp3', 'wav', 'ogg', 'flac', 'm4a', 'webm'}
}

detector = DeepfakeDetector()

# ================= HELPERS =================
def get_media_type(filename):
    if '.' not in filename:
        return None
    ext = filename.rsplit('.', 1)[1].lower()
    for ftype, exts in ALLOWED_EXTENSIONS.items():
        if ext in exts:
            return ftype
    return None


# ================= AUDIO → SPECTROGRAM =================
def audio_to_spectrogram(file_path):
    try:
        y, sr = librosa.load(file_path, sr=22050)

        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        spec_path = file_path + "_spec.png"

        plt.figure(figsize=(3, 3))
        plt.axis('off')
        plt.imshow(mel_spec_db, aspect='auto', origin='lower')
        plt.savefig(spec_path, bbox_inches='tight', pad_inches=0)
        plt.close()

        return spec_path

    except Exception as e:
        print("❌ Spectrogram Error:", e)
        return None


# ================= ROUTES =================
@app.route('/')
def index():
    return render_template('index.html')


# ================= COMMON ANALYSIS =================
def process_file(file, media_type):
    start_time = time.time()

    if file.filename == '':
        return {'error': 'No file selected'}, 400

    filename = secure_filename(f"{uuid.uuid4()}_{file.filename}")
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], media_type + 's', filename)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    file.save(save_path)

    print(f"\n🔍 Processing {media_type.upper()} -> {file.filename}")

    try:
        steps = [
            "Detecting faces...",
            "Extracting features...",
            "Running deepfake model...",
            "Analyzing inconsistencies...",
            "Finalizing result..."
        ]

        # ================= AUDIO =================
        if media_type == "audio":
            print("🎧 Converting audio to spectrogram...")
            spec_path = audio_to_spectrogram(save_path)

            if spec_path is None:
                return {'error': 'Audio processing failed'}, 500

            print("🧠 Running CNN on spectrogram...")

            try:
                result = detector.analyze(spec_path, "audio")
            except Exception as e:
                print("⚠️ Audio model failed, fallback:", e)
                result = {
                    "is_deepfake": False,
                    "confidence": 50,
                    "faces_detected": 0
                }

            # cleanup
            if os.path.exists(spec_path):
                os.remove(spec_path)

        # ================= IMAGE / VIDEO =================
        else:
            result = detector.analyze(save_path, media_type)

        # ================= SAFE RESPONSE =================
        processing_time = round(time.time() - start_time, 3)

        response = {
            "is_deepfake": bool(result.get("is_deepfake", False)),
            "confidence": float(result.get("confidence", 0)),
            "faces_detected": int(result.get("faces_detected", 0)),
            "authenticity_score": float(result.get("authenticity_score", 0)),
            "processing_time": processing_time,
            "analysis_steps": steps,
            "media_type": media_type,
            "filename": file.filename
        }

        print(f"✅ RESULT → Fake: {response['is_deepfake']} | Confidence: {response['confidence']}%")

        return response, 200

    except Exception as e:
        print("❌ ERROR:", e)
        return {'error': str(e)}, 500

    finally:
        if os.path.exists(save_path):
            os.remove(save_path)


# ================= ROUTES =================
@app.route('/api/analyze/<media_type>', methods=['POST'])
def analyze_with_type(media_type):

    if media_type not in ['image', 'video', 'audio']:
        return jsonify({'error': 'Invalid media type'}), 400

    file = request.files.get('file')

    if not file:
        return jsonify({'error': 'No file uploaded'}), 400

    response, status = process_file(file, media_type)
    return jsonify(response), status


@app.route('/api/analyze', methods=['POST'])
def analyze():
    file = request.files.get('file')

    if not file:
        return jsonify({'error': 'No file uploaded'}), 400

    media_type = get_media_type(file.filename)

    if not media_type:
        return jsonify({'error': 'Unsupported file type'}), 400

    response, status = process_file(file, media_type)
    return jsonify(response), status


# ================= REAL-TIME =================
@app.route('/api/analyze/realtime', methods=['POST'])
def analyze_realtime():
    data = request.get_json()

    if not data or 'frame' not in data:
        return jsonify({'error': 'No frame data'}), 400

    try:
        result = detector.analyze_base64_frame(data['frame'])

        return jsonify({
            "is_deepfake": bool(result.get("is_deepfake", False)),
            "confidence": float(result.get("confidence", 0)),
            "faces_detected": int(result.get("faces_detected", 0))
        })

    except Exception as e:
        print("[REALTIME ERROR]", e)
        return jsonify({'error': str(e)}), 500


# ================= START =================
if __name__ == '__main__':
    for ftype in ['images', 'videos', 'audio']:
        os.makedirs(f'uploads/{ftype}', exist_ok=True)

    print("🚀 Server running on http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)