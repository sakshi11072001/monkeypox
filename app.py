import os
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Set upload folder for images
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Absolute path to your model file (use raw string format for spaces)
model_path = r"C:\Users\SAKSHI JAIN\Desktop\MonkeyPox\model\monkeypox_densenet_model.h5"

# Check if the model file exists
if not os.path.exists(model_path):
    print(f"Error: The file at {model_path} does not exist!")
else:
    print("Model file exists!")

# Load your Keras model (Update path if necessary)
def load_keras_model():
    if os.path.exists(model_path):
        model = load_model(model_path)  # Load model using the correct path
        return model
    else:
        print(f"Error: The file at {model_path} is not found!")
        return None

model = load_keras_model()

# Define image transformation (Resize and normalize the image for the model)
def transform_image(image):
    image = image.resize((224, 224))  # Resize to the input size expected by your model
    image_array = np.array(image) / 255.0  # Normalize the image
    return np.expand_dims(image_array, axis=0)  # Add batch dimension

@app.route('/')
def index():
    return render_template('index.html')  # Your existing HTML form

@app.route('/predict', methods=['POST'])
def predict():
    # Check if both image and symptoms are provided in the form
    if 'image' not in request.files or 'symptoms' not in request.form:
        return jsonify({'error': 'Please provide both symptoms and an image'}), 400

    # Get text input (symptoms)
    symptoms = request.form['symptoms']

    # Get image file
    file = request.files['image']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Open and transform the image
    image = Image.open(filepath).convert('RGB')  # Convert image to RGB (if needed)
    image_array = transform_image(image)  # Transform the image (resize and normalize)

    # Run prediction with the model
    if model:
        prediction = model.predict(image_array)

        # Get the predicted class (this depends on your model's output)
        predicted_class = np.argmax(prediction, axis=1)[0]  # Assuming it's a classification model

        # Map predicted class to a label (if applicable)
        class_labels = ['Not Monkeypox', 'Monkeypox']
        predicted_label = class_labels[predicted_class]

        # Create response JSON
        response = {
            "symptoms": symptoms,
            "image_filename": filename,
            "prediction": predicted_label  # Return the predicted class label
        }

        return jsonify(response)  # Return the response as JSON
    else:
        return jsonify({'error': 'Model not loaded correctly'}), 500


if __name__ == '__main__':
    app.run(debug=True)
