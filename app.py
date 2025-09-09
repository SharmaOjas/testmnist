import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np
from PIL import Image

st.header("Simple TensorFlow Streamlit App")
model = load_model('model.h5')  # Your model file

# Optional: set your own classes
CLASS_NAMES = ['Class1', 'Class2', 'Class3']

uploaded_file = st.file_uploader("Upload an image...", type=['jpg', 'png', 'jpeg'])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded.', use_column_width=True)
    img = image.resize((224, 224))  # Use your model's input size
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    prediction = model.predict(img)
    st.write("Predicted Label:", CLASS_NAMES[np.argmax(prediction)])
