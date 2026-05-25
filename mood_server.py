import os
import json
import tempfile
import traceback
import numpy as np
import librosa
from flask import Flask, request, jsonify
from catboost import CatBoostClassifier
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

MODEL_DIR = "catboost_models"
PORT = 54321

# Метаданные
with open(os.path.join(MODEL_DIR, "metadata.json"), "r", encoding="utf-8") as f:
    metadata = json.load(f)
MOOD_LIST = metadata["mood_list"]
FEATURE_COLS = metadata["feature_columns"]
THRESHOLD = float(metadata["threshold"])

# Нормализация
with open(os.path.join(MODEL_DIR, "scaler.json"), "r") as f:
    scaler_data = json.load(f)
scaler = StandardScaler()
scaler.mean_ = np.array(scaler_data["mean"])
scaler.scale_ = np.array(scaler_data["std"])


cb_models = []
for mood in MOOD_LIST:
    model = CatBoostClassifier()
    model.load_model(os.path.join(MODEL_DIR, f"cb_{mood}.cbm"))
    cb_models.append(model)

# Изотонический калиьратор
class SimpleIsotonic:
    def __init__(self, x, y):
        self.x = np.array(x)
        self.y = np.array(y)
    def predict(self, prob):
        x, y = self.x, self.y
        if prob <= x[0]:
            return y[0]
        if prob >= x[-1]:
            return y[-1]
        for i in range(len(x) - 1):
            if prob >= x[i] and prob <= x[i+1]:
                return y[i] + (y[i+1] - y[i]) * (prob - x[i]) / (x[i+1] - x[i])
        return prob

with open(os.path.join(MODEL_DIR, "isotonic.json"), "r") as f:
    iso_data = json.load(f)
calibrators = {}
for item in iso_data:
    calibrators[item["mood"]] = SimpleIsotonic(item["x"], item["y"])

# Признаки
def extract_features(audio_path, sr=22050, duration=30):
    y, sr = librosa.load(audio_path, sr=sr, mono=True, duration=duration)
    features = {}
    # Tempo
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    features['tempo'] = float(tempo[0]) if hasattr(tempo, '__len__') else float(tempo)
    # RMS
    rms = librosa.feature.rms(y=y)
    features['rms_mean'] = float(rms.mean())
    features['rms_std']  = float(rms.std())
    # Спектральный центроид
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features['centroid_mean'] = float(centroid.mean())
    # Спектральная ширина
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features['bandwidth_mean'] = float(bandwidth.mean())
    # Спектральный спад
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features['rolloff_mean'] = float(rolloff.mean())
    # ZCR
    zcr = librosa.feature.zero_crossing_rate(y)
    features['zcr_mean'] = float(zcr.mean())
    # MFCC (5)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=5)
    for i in range(5):
        features[f'mfcc_{i+1}_mean'] = float(mfcc[i].mean())
    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features['chroma_mean'] = float(chroma.mean())
    # Harmonic ratio
    y_harm, y_perc = librosa.effects.hpss(y)
    harm_energy = np.sum(y_harm**2)
    perc_energy = np.sum(y_perc**2)
    features['harmonic_ratio'] = float(harm_energy / (harm_energy + perc_energy + 1e-10))
    return features

def predict_mood(audio_path):
    feat = extract_features(audio_path)
    scaled = np.array([feat[col] for col in FEATURE_COLS]).reshape(1, -1)
    scaled = scaler.transform(scaled)
    result = {}
    for mood, model in zip(MOOD_LIST, cb_models):
        prob_raw = model.predict_proba(scaled)[0, 1]
        if mood in calibrators:
            prob_cal = calibrators[mood].predict(prob_raw)
        else:
            prob_cal = prob_raw
        if prob_cal >= THRESHOLD:
            result[mood] = float(prob_cal)
    return result

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No audio file provided"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400

    suffix = os.path.splitext(file.filename)[1] if file.filename else '.mp3'
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        moods = predict_mood(tmp_path)
        return jsonify({"moods": moods})
    except Exception as e:
        print("=" * 50)
        print("ERROR in /predict:")
        traceback.print_exc()
        print("=" * 50)
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500
    finally:
        os.unlink(tmp_path)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=PORT, debug=False)