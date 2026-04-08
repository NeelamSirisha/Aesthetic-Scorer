import cv2
import numpy as np

# Load Haar Cascade for face detection (built-in OpenCV)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def get_brightness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)

def get_sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def get_contrast(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.std(gray)

def get_colorfulness(image):
    (B, G, R) = cv2.split(image.astype("float"))
    return np.mean(np.abs(R - G) + np.abs(G - B) + np.abs(B - R))

def detect_faces(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    return faces

def face_quality_score(image, faces):
    if len(faces) == 0:
        return 0

    scores = []
    for (x, y, w, h) in faces:
        face = image[y:y+h, x:x+w]
        sharpness = get_sharpness(face)
        scores.append(min(sharpness / 1000, 1))

    return np.mean(scores)

def aesthetic_score(image):
    brightness = get_brightness(image) / 255
    sharpness = min(get_sharpness(image) / 1000, 1)
    contrast = get_contrast(image) / 128
    colorfulness = min(get_colorfulness(image) / 255, 1)

    faces = detect_faces(image)
    face_score = face_quality_score(image, faces)

    # Slightly smarter weighted average
    score = (
        0.2 * brightness +
        0.25 * sharpness +
        0.2 * contrast +
        0.2 * colorfulness +
        0.15 * face_score   # NEW: face importance
    )

    return round(score * 10, 2), len(faces)