from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open('logistic_regression_model.pkl', 'rb'))

@app.route('/')
def home():
    return "Customer Churn Prediction API Running!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    input_data = np.array(data['features']).reshape(1, -1)
    prediction = model.predict(input_data)
    result = "Customer will leave" if prediction[0] == 1 else "Customer will stay"
    return jsonify({'prediction': result})

if __name__ == '__main__':
    app.run(debug=True)
