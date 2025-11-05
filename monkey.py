from flask import Flask, render_template, request, jsonify
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained model with correct path
model_path = r"C:\Users\SAKSHI JAIN\Downloads\monkeypox_densenet_model.h5"
model = load_model(model_path)
class_labels = ["Normal", "Measles", "Monkeypox", "Chickenpox"]

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction, axis=1)[0]
    return class_labels[predicted_class]

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
    
    if not (file.filename.endswith(".jpg") or file.filename.endswith(".png")):
        return jsonify({"error": "Invalid file format. Only JPG and PNG allowed."}), 400
    
    img_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(img_path)
    
    prediction = predict_image(img_path)
    symptoms = request.form.get("symptoms", "No symptoms provided")
    
    # Optionally remove the uploaded image after prediction
    os.remove(img_path)
    
    return jsonify({"prediction": prediction, "symptoms": symptoms})

if __name__ == "__main__":
    app.run(debug=True)
