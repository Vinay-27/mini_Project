
import base64
import os
from pathlib import Path

import cv2
import numpy as np

from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    Response
)

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array


# ==========================================
# 1. PROJECT PATHS AND MODEL LOADING
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

face_net = cv2.dnn.readNet(
    str(ROOT / "face_detector" / "deploy.prototxt"),
    str(ROOT / "face_detector" / "res10_300x300_ssd_iter_140000.caffemodel")
)

mask_model = load_model(
    str(ROOT / "mask_detector.h5"),
    compile=False
)

app = Flask(
    __name__,
    template_folder="../frontend/templates",
    static_folder="../frontend/static"
)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# ==========================================
# 2. FACE MASK DETECTION FUNCTION
# ==========================================

def detect_masks(image):

    height, width = image.shape[:2]

    blob = cv2.dnn.blobFromImage(
        image,
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    face_net.setInput(blob)
    detections = face_net.forward()

    faces = []
    locations = []

    for index in range(detections.shape[2]):

        confidence = float(detections[0, 0, index, 2])

        if confidence < 0.5:
            continue

        box = detections[0, 0, index, 3:7] * np.array(
            [width, height, width, height]
        )

        start_x, start_y, end_x, end_y = box.astype("int")

        start_x = max(0, start_x)
        start_y = max(0, start_y)

        end_x = min(width - 1, end_x)
        end_y = min(height - 1, end_y)

        face = image[start_y:end_y, start_x:end_x]

        if face.size == 0:
            continue

        face = cv2.cvtColor(
            cv2.resize(face, (224, 224)),
            cv2.COLOR_BGR2RGB
        )

        faces.append(
            preprocess_input(img_to_array(face))
        )

        locations.append(
            (start_x, start_y, end_x, end_y)
        )

    predictions = (
        mask_model.predict(
            np.array(faces),
            batch_size=12,
            verbose=0
        )
        if faces else []
    )

    results = []

    for (sx, sy, ex, ey), (mask, without_mask) in zip(
        locations, predictions
    ):

        label = "Mask" if mask > without_mask else "No Mask"

        confidence = float(max(mask, without_mask))

        color = (
            (46, 204, 113)
            if label == "Mask"
            else (231, 76, 60)
        )

        cv2.rectangle(
            image,
            (sx, sy),
            (ex, ey),
            color,
            2
        )

        cv2.putText(
            image,
            f"{label}: {confidence * 100:.1f}%",
            (sx, max(25, sy - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        results.append({
            "label": label,
            "confidence": round(confidence * 100, 1)
        })

    return image, results


# ==========================================
# 3. LIVE WEBCAM VIDEO GENERATOR
# ==========================================

def generate_frames():

    # Open laptop webcam.
    camera_index = int(os.getenv("CAMERA_INDEX", "0"))

    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if not camera.isOpened():

        camera.release()

        error_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        cv2.putText(
            error_frame,
            "Unable to access webcam!",
            (80, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        success, buffer = cv2.imencode(".jpg", error_frame)

        if success:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

        return

    # Set camera resolution.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:

        while True:

            success, frame = camera.read()

            if not success:
                break

            # Apply existing face mask detection.
            annotated_frame, results = detect_masks(frame)

            # Display number of detected faces.
            cv2.putText(
                annotated_frame,
                f"Faces Detected: {len(results)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            # Convert frame to JPEG.
            success, buffer = cv2.imencode(
                ".jpg",
                annotated_frame
            )

            if not success:
                continue

            frame_bytes = buffer.tobytes()

            # Send frame to browser.
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )

    finally:

        # Release webcam when streaming ends.
        camera.release()


# ==========================================
# 4. HOME PAGE
# ==========================================

@app.get("/")
def index():

    return render_template("index.html")


# ==========================================
# 5. LIVE VIDEO PAGE
# ==========================================

@app.get("/live")
def live():

    return render_template("live_video.html")


# ==========================================
# 6. LIVE VIDEO STREAM
# ==========================================

@app.get("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache"
        }
    )


# ==========================================
# 7. HEALTH CHECK API
# ==========================================

@app.get("/api/health")
def health():

    return jsonify({
        "status": "ok",
        "model_loaded": True
    })


# ==========================================
# 8. IMAGE UPLOAD PREDICTION API
# ==========================================

@app.post("/api/predict")
def predict():

    uploaded = request.files.get("image")

    if not uploaded or not uploaded.filename:

        return jsonify({
            "error": "Please choose an image."
        }), 400

    image = cv2.imdecode(
        np.frombuffer(uploaded.read(), np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:

        return jsonify({
            "error": "The uploaded file is not a valid image."
        }), 400

    annotated, results = detect_masks(image)

    success, encoded = cv2.imencode(
        ".jpg",
        annotated
    )

    if not success:

        return jsonify({
            "error": "Could not create the result image."
        }), 500

    return jsonify({
        "detections": results,
        "image": "data:image/jpeg;base64,"
        + base64.b64encode(encoded).decode("utf-8")
    })


# ==========================================
# 9. RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5000")),
        debug=True,
        threaded=True,
        use_reloader=False
    )
