from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)



with open("placement_model.pkl", "rb") as file:
    model = pickle.load(file)

'''with open("scaler.pkl", "rb") as file:
    model = pickle.load(file)'''


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    cgpa = float(request.form['cgpa'])
    iq = float(request.form['iq'])

    features = np.array([[cgpa, iq]])

    #features = scaler.transform(features)

    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "Student Will Be Placed"
    else:
        result = "Student Will Not Be Placed"

    return render_template(
        'index.html',
        prediction_text=result
    )

if __name__ == "__main__":
    app.run(debug=True)