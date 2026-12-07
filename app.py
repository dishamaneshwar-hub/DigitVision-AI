import os
import cv2
import numpy as np
import pandas as pd
import gradio as gr
import tensorflow as tf
from tensorflow.keras import layers, models

MODEL_PATH = "digitvision_cnn.keras"

def build_model():
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(10, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def load_or_train():
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        (_, _), (xt, yt) = tf.keras.datasets.mnist.load_data()
        xt = xt.astype("float32")[..., None] / 255.0
        loss, acc = model.evaluate(xt, yt, verbose=0)
        return model, float(acc), "Loaded saved CNN model"
    (x, y), (xt, yt) = tf.keras.datasets.mnist.load_data()
    x = x.astype("float32")[..., None] / 255.0
    xt = xt.astype("float32")[..., None] / 255.0
    model = build_model()
    model.fit(
        x, y, epochs=4, batch_size=128,
        validation_split=0.1, verbose=2
    )
    loss, acc = model.evaluate(xt, yt, verbose=0)
    model.save(MODEL_PATH)
    return model, float(acc), "CNN trained and saved"

MODEL, TEST_ACCURACY, MODEL_STATUS = load_or_train()
HISTORY = []

def to_gray(image):
    if image is None:
        raise ValueError("Please provide an image or draw a digit.")
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr.astype(np.uint8)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
    elif arr.ndim == 3:
        gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError("Unsupported image format.")
    return gray

def preprocess(image):
    gray = to_gray(image)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    border = np.concatenate([binary[0, :], binary[-1, :],
                             binary[:, 0], binary[:, -1]])
    if border.mean() > 127:
        binary = 255 - binary
    points = cv2.findNonZero(binary)
    if points is None:
        raise ValueError("No digit detected. Use dark writing on a light background.")
    x, y, w, h = cv2.boundingRect(points)
    crop = binary[y:y+h, x:x+w]
    scale = 20.0 / max(w, h)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    ox, oy = (28-nw)//2, (28-nh)//2
    canvas[oy:oy+nh, ox:ox+nw] = resized
    return canvas.astype("float32")[None, ..., None] / 255.0, canvas

def predict_one(image, source="Upload"):
    batch, preview = preprocess(image)
    probs = MODEL.predict(batch, verbose=0)[0]
    digit = int(np.argmax(probs))
    confidence = float(probs[digit])
    HISTORY.append({
        "Input": source,
        "Prediction": digit,
        "Confidence (%)": round(confidence*100, 2)
    })
    result = (
        f"## Predicted digit: **{digit}**\n\n"
        f"**Model confidence:** {confidence*100:.2f}%\n\n"
        f"*Confidence is the model's score, not a guarantee of correctness.*"
    )
    scores = {str(i): float(probs[i]) for i in range(10)}
    return result, scores, preview

def upload_predict(image):
    try:
        return predict_one(image, "Image upload")
    except Exception as e:
        return f"**Could not predict:** {e}", {}, None

def draw_predict(image):
    try:
        return predict_one(image, "Drawing")
    except Exception as e:
        return f"**Could not predict:** {e}", {}, None

def multi_predict(image):
    try:
        gray = to_gray(image)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        border = np.concatenate([binary[0, :], binary[-1, :],
                                 binary[:, 0], binary[:, -1]])
        if border.mean() > 127:
            binary = 255 - binary
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        boxes = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if h >= 8 and w >= 2 and area >= 8:
                boxes.append((x, y, w, h))
        boxes.sort(key=lambda b: b[0])
        if not boxes:
            raise ValueError("No separate digits detected.")
        rows, digits = [], []
        for x, y, w, h in boxes:
            x1, y1 = max(0, x-5), max(0, y-5)
            x2, y2 = min(binary.shape[1], x+w+5), min(binary.shape[0], y+h+5)
            crop = binary[y1:y2, x1:x2]
            batch, _ = preprocess(crop)
            probs = MODEL.predict(batch, verbose=0)[0]
            digit = int(np.argmax(probs))
            conf = float(np.max(probs))*100
            digits.append(str(digit))
            rows.append({"Position": len(rows)+1, "Digit": digit,
                         "Confidence (%)": round(conf, 2)})
        number = "".join(digits)
        HISTORY.append({"Input": "Multiple digits", "Prediction": number,
                        "Confidence (%)": None})
        return f"## Recognized sequence: **{number}**", pd.DataFrame(rows)
    except Exception as e:
        return f"**Could not recognize sequence:** {e}", pd.DataFrame(
            columns=["Position", "Digit", "Confidence (%)"])

def dashboard():
    df = pd.DataFrame(HISTORY)
    summary = (
        f"### Model status\n{MODEL_STATUS}\n\n"
        f"### MNIST test accuracy\n**{TEST_ACCURACY*100:.2f}%**\n\n"
        f"*This is the measured accuracy on the MNIST test set, "
        f"not a guarantee for every uploaded handwriting sample.*\n\n"
        f"### Predictions made this session\n**{len(HISTORY)}**"
    )
    return summary, df

with gr.Blocks(theme=gr.themes.Soft(), title="DigitVision AI") as demo:
    gr.Markdown(
        "# ✍️ DigitVision AI\n"
        "### CNN-based handwritten digit recognition\n"
        "Upload a digit, draw one, or recognize a horizontal row of separated digits."
    )
    gr.Markdown(
        f"**Measured MNIST test accuracy:** {TEST_ACCURACY*100:.2f}%  |  "
        f"**Model:** CNN  |  **Classes:** 0–9"
    )
    with gr.Tabs():
        with gr.Tab("📤 Upload image"):
            inp = gr.Image(type="numpy", label="Upload one handwritten digit")
            btn = gr.Button("Recognize digit", variant="primary")
            out = gr.Markdown()
            chart = gr.Label(num_top_classes=10, label="Class probabilities")
            preview = gr.Image(label="28×28 preprocessed image")
            btn.click(upload_predict, inp, [out, chart, preview])
        with gr.Tab("✍️ Draw digit"):
            sketch = gr.Sketchpad(
                type="numpy", label="Draw one digit",
                canvas_size=(280, 280)
            )
            draw_btn = gr.Button("Recognize drawing", variant="primary")
            draw_out = gr.Markdown()
            draw_chart = gr.Label(num_top_classes=10, label="Class probabilities")
            draw_preview = gr.Image(label="28×28 preprocessed image")
            draw_btn.click(draw_predict, sketch, [draw_out, draw_chart, draw_preview])
        with gr.Tab("🔢 Multiple digits"):
            gr.Markdown(
                "Upload a **single horizontal row** of separated digits, such as 12345. "
                "Crop to the number field; avoid printed labels and boxes."
            )
            multi_in = gr.Image(type="numpy", label="Upload digit row")
            multi_btn = gr.Button("Recognize sequence", variant="primary")
            multi_out = gr.Markdown()
            multi_table = gr.Dataframe(
                headers=["Position", "Digit", "Confidence (%)"],
                label="Per-digit results"
            )
            multi_btn.click(multi_predict, multi_in, [multi_out, multi_table])
        with gr.Tab("📊 Dashboard"):
            refresh = gr.Button("Refresh dashboard")
            dash = gr.Markdown()
            table = gr.Dataframe(label="Session prediction history")
            refresh.click(dashboard, outputs=[dash, table])
            demo.load(dashboard, outputs=[dash, table])
    gr.Markdown(
        "---\n"
        "**Limitations:** The model is trained on MNIST. Real-world handwriting, "
        "overlapping digits, connected writing, and full-page forms can be harder. "
        "Multiple-digit mode uses simple connected-component segmentation and "
        "works best when digits are clearly separated."
    )

if __name__ == "__main__":
    demo.launch()
