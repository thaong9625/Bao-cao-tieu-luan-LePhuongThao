import re
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify
from lime.lime_text import LimeTextExplainer

app = Flask(__name__)

# Nạp mô hình đã huấn luyện từ file .pkl
bundle = joblib.load("model_bundle.pkl")
PIPELINES = bundle["pipelines"]
INTENTS = bundle["intents"]
GROUPS = bundle["groups"]

# Khởi tạo bộ giải thích LIME
explainer = LimeTextExplainer(class_names=INTENTS, random_state=42)

def clean_text(text):
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text

@app.route("/")
def home():
    return render_template("index.html", models=list(PIPELINES.keys()))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    raw_text = data.get("text", "")
    model_name = data.get("model", "LinearSVC (Calibrated)")

    if not raw_text.strip():
        return jsonify({"error": "Vui lòng nhập câu hỏi tiếng Anh!"}), 400

    cleaned = clean_text(raw_text)
    pipe = PIPELINES.get(model_name, PIPELINES["LinearSVC (Calibrated)"])

    # 1. Dự đoán xác suất trên 12 lớp
    probs = pipe.predict_proba([cleaned])[0]
    top_idx = int(np.argmax(probs))
    pred_intent = INTENTS[top_idx]
    pred_group = GROUPS[pred_intent]
    confidence = float(probs[top_idx])

    # Lấy Top 4 nhãn có xác suất cao nhất
    top4_idx = np.argsort(probs)[::-1][:4]
    top_predictions = [
        {
            "intent": INTENTS[i],
            "group": GROUPS[INTENTS[i]],
            "prob": round(float(probs[i]) * 100, 2)
        }
        for i in top4_idx
    ]

    # 2. Chạy giải thích cục bộ LIME (lấy 6 từ khóa quan trọng nhất)
    exp = explainer.explain_instance(
        cleaned,
        pipe.predict_proba,
        num_features=6,
        labels=[top_idx],
        num_samples=500
    )
    lime_weights = [
        {"word": word, "weight": round(float(weight), 4)}
        for word, weight in exp.as_list(label=top_idx)
    ]

    return jsonify({
        "cleaned_text": cleaned,
        "intent": pred_intent,
        "group": pred_group,
        "confidence": round(confidence * 100, 2),
        "local_r2": round(float(exp.score), 3),
        "top_predictions": top_predictions,
        "lime_weights": lime_weights
    })

if __name__ == "__main__":
    print("Đang khởi chạy Web Demo tại địa chỉ: http://127.0.0.1:5000")
    app.run(debug=False, port=5000)