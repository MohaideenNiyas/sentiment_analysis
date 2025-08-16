import streamlit as st
from streamlit_drawable_canvas import st_canvas
import numpy as np
from tensorflow import keras
import matplotlib.pyplot as plt
from PIL import Image

# Load the pre-trained model
model = keras.models.load_model('mnist_cnn.h5')

st.title("Handwritten Digit Recognition")
st.write("Draw a digit (0-9) in the box below")

# Create a canvas component
canvas_result = st_canvas(
    fill_color="rgb(0, 0, 0)",  # Black background
    stroke_width=15,
    stroke_color="rgb(255, 255, 255)",  # White drawing
    background_color="rgb(0, 0, 0)",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if canvas_result.image_data is not None:
    # Process the drawn image
    img = Image.fromarray(canvas_result.image_data.astype('uint8'))
    img = img.convert('L')  # Convert to grayscale
    img = img.resize((28, 28))
    img_array = np.array(img)
    img_array = img_array.reshape(1, 28, 28, 1)
    img_array = img_array.astype('float32') / 255.0
    
    # Make prediction
    prediction = model.predict(img_array)
    predicted_digit = np.argmax(prediction)
    
    st.subheader(f"Predicted Digit: {predicted_digit}")
    st.write(f"Confidence: {np.max(prediction) * 100:.2f}%")
    
    # Display prediction probabilities
    fig, ax = plt.subplots()
    ax.bar(range(10), prediction[0])
    ax.set_xticks(range(10))
    ax.set_title("Prediction Probabilities")
    ax.set_xlabel("Digit")
    ax.set_ylabel("Probability")
    st.pyplot(fig)