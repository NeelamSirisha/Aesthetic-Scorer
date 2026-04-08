import streamlit as st
import cv2
import numpy as np
from model import aesthetic_score, detect_faces

st.set_page_config(page_title="Aesthetic Scorer", layout="centered")

st.title("📸 AI Aesthetic Scorer (Face-Aware)")
st.write("Upload an image to evaluate its aesthetic quality.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    # Convert uploaded file to OpenCV image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Detect faces
    faces = detect_faces(image)

    # Draw bounding boxes
    for (x, y, w, h) in faces:
        cv2.rectangle(image_rgb, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Compute score
    score, face_count = aesthetic_score(image)

    # Display image
    st.image(image_rgb, caption="Processed Image", use_container_width=True)

    # Display results
    st.subheader(f"✨ Aesthetic Score: {score} / 10")
    st.write(f"👤 Faces Detected: {face_count}")

    # Interpretation
    if score > 7:
        st.success("High aesthetic quality image!")
    elif score > 4:
        st.info("Moderate aesthetic quality.")
    else:
        st.warning("Low aesthetic quality.")