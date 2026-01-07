from flask import Flask, request, jsonify
import numpy as np
from PIL import Image
import io
import tensorflow as tf
from functools import lru_cache

# Create Flask app
app = Flask(__name__)

# Load the trained model
# model = tf.keras.models.load_model('best_model.keras')

# Cache model loading
@lru_cache(maxsize=1)
def load_model():
    # Consider using a smaller model or TensorFlow Lite for production
    return tf.keras.models.load_model('best_model.keras')


# Define class names for CIFAR-10
class_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# Preprocess the image for model prediction
def preprocess_image(image):
    # Resize to 32x32 (CIFAR-10 input size)
    image = image.resize((32, 32))
    # Convert to numpy array and normalize
    image = np.array(image) / 255.0
    # Add batch dimension
    image = np.expand_dims(image, axis=0)
    return image


# Create an API endpoint for image classification
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    try:
        # Read the image file
        file = request.files['file'].read()
        image = Image.open(io.BytesIO(file))
        
        # Preprocess the image
        processed_image = preprocess_image(image)

        # Load model only when needed
        model = load_model()
        
        # Make prediction
        predictions = model.predict(processed_image)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        # Prepare response
        response = {
            'class': class_names[predicted_class],
            'confidence': confidence,
            'all_predictions': {name: float(score) for name, score in zip(class_names, predictions[0])}
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# Create a home page with instructions
@app.route('/')
def home():
    return """
    <h1>CIFAR-10 Image Classification API</h1>
    <p>Local Testing via curl: curl -X POST -F "file=@test_image.jpg" http://localhost:5000/predict</p>
    <p>Production Testing via curl: curl -X POST -F "file=@test_image.jpg" https://cuiwen-image-classification-api.onrender.com/predict</p>
    """


if __name__ == '__main__':
    # For local
    # app.run(host='0.0.0.0', port=5000, debug=True)
    
    # For development only
    app.run(threaded=True)
