from flask import Flask, request, jsonify
import pandas as pd
import pickle
import os
import subprocess

app = Flask(__name__)


@app.route('/')
def home():
    return "API Qualité de l'air"


@app.route('/models', methods=['GET'])
def get_models():
    files = os.listdir('models')
    return jsonify(files)


@app.route('/train', methods=['GET'])
def train_models():
    subprocess.run(['python', 'train_models.py'])
    return jsonify({"message": "Entraînement terminé"})


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    model_name = data['model']
    values = data['values']

    model = pickle.load(open(f"models/{model_name}.pkl", "rb"))
    prediction = model.predict([values])

    return jsonify({"prediction": str(prediction[0])})


if __name__ == '__main__':
    app.run(debug=True)