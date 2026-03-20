import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import time

def detect_and_predict_mask(frame, faceNet, maskNet):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
        (104.0, 177.0, 123.0), swapRB=False, crop=False)
    faceNet.setInput(blob)
    detections = faceNet.forward()
    faces, locs, preds = [], [], []
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))
            face = frame[startY:endY, startX:endX]
            if face.size == 0:
                continue
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)
            faces.append(face)
            locs.append((startX, startY, endX, endY))
    if len(faces) > 0:
        faces = np.array(faces, dtype="float32")
        preds = maskNet.predict(faces, batch_size=32)
    return (locs, preds)

# ---- Load Models ----
print("[INFO] Loading face detector model...")
prototxtPath = os.path.sep.join(["face_detector", "deploy.prototxt"])
weightsPath = os.path.sep.join(["face_detector", "res10_300x300_ssd_iter_140000.caffemodel"])
faceNet = cv2.dnn.readNet(prototxtPath, weightsPath)

print("[INFO] Loading mask detector model...")
maskNet = load_model("mask_detector.keras")

# ---- Camera Setup ----
print("[INFO] Starting video stream...")
cap = cv2.VideoCapture(0 + cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
time.sleep(2)

# ---- Tracking Variables ----
mask_count = 0
no_mask_count = 0
total_frames = 0

# ---- Full Screen ----
cv2.namedWindow("Face Mask Detector", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Face Mask Detector", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
print("[INFO] Press Q to quit and see final report!")

# ---- Main Loop ----
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        time.sleep(0.1)
        continue

    total_frames += 1
    (locs, preds) = detect_and_predict_mask(frame, faceNet, maskNet)

    for (box, pred) in zip(locs, preds):
        (startX, startY, endX, endY) = box
        (mask, withoutMask) = pred
        label = "Mask" if mask > 0.85 else "No Mask"
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
        label_text = "{}: {:.2f}%".format(label, max(mask, withoutMask) * 100)

        if label == "Mask":
            mask_count += 1
        else:
            no_mask_count += 1

        cv2.putText(frame, label_text, (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

    cv2.putText(frame, f"Mask Frames: {mask_count}", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"No Mask Frames: {no_mask_count}", (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, "Press Q to quit", (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Face Mask Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# ---- Final Report ----
print("\n" + "="*40)
print("       FINAL DETECTION REPORT")
print("="*40)
print(f"Total Frames Analyzed : {total_frames}")
print(f"Frames With Mask      : {mask_count}")
print(f"Frames Without Mask   : {no_mask_count}")
print("-"*40)

if mask_count > no_mask_count:
    print("✅ RESULT: Person was WEARING MASK")
elif no_mask_count > mask_count:
    print("❌ RESULT: Person was NOT WEARING MASK")
else:
    print("⚠️  RESULT: Could not determine clearly")

print("="*40)
