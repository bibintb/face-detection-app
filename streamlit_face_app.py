import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.title("Face Detection from Photo")

# Load face detection model
@st.cache_resource
def load_model():
    return cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

face_cascade = load_model()

# Camera input
camera = st.camera_input("Take a picture")

if camera:
    # Convert to OpenCV format
    image = Image.open(camera)
    img_array = np.array(image)
    
    # Convert RGB to BGR for OpenCV
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    # Draw rectangles around faces
    for (x, y, w, h) in faces:
        cv2.rectangle(img_array, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(img_array, 'Face', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    
    # Display results
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        st.image(image)
    with col2:
        st.subheader(f"Detected: {len(faces)} face(s)")
        st.image(img_array)
