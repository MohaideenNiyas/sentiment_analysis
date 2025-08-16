from flask_app import Flask, render_template, request, jsonify
import numpy as np
import cv2
from tensorflow import keras
import base64
import io
from PIL import Image

app = Flask(__name__)
model = keras.models.load_model('mnist_cnn.h5')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get the image data from the request
    data = request.get_json()
    image_data = data['image'].split(',')[1]
    image = Image.open(io.BytesIO(base64.b64decode(image_data)))
    
    # Convert to grayscale and resize
    image = image.convert('L')
    image = image.resize((28, 28))
    img_array = np.array(image)
    img_array = img_array.reshape(1, 28, 28, 1)
    img_array = img_array.astype('float32') / 255.0
    
    # Make prediction
    prediction = model.predict(img_array)
    predicted_digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction))
    
    return jsonify({
        'digit': predicted_digit,
        'confidence': confidence,
        'probabilities': prediction[0].tolist()
    })

if __name__ == '__main__':
    app.run(debug=True)