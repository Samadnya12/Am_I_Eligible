from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [float(x) for x in request.form.values()]
        final_input = scaler.transform([features])
        prediction = model.predict(final_input)
        prob = model.predict_proba(final_input)[0][1]

        if prediction[0] == 1:
            result = f"✅ Congratulations! You're likely to be admitted. (Chance: {prob*100:.2f}%)"
        else:
            result = f"❌ Better luck next time. (Chance: {prob*100:.2f}%)"
    except:
        result = "⚠️ Please enter valid numeric inputs."

    return render_template('index.html', prediction_text=result)

if __name__ == '__main__':
    app.run(debug=True)

