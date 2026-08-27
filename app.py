from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("placement_model.pkl")
scaler = joblib.load("placement_scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    sample = pd.DataFrame({

        "CGPA":[float(data["cgpa"])],

        "Aptitude":[float(data["aptitude"])],

        "Internship":[int(data["internship"])]

    })

    sample_scaled = scaler.transform(sample)

    prediction = model.predict(sample_scaled)

    return jsonify({

        "prediction":prediction[0]

    })


if __name__=="__main__":
    app.run(debug=True)