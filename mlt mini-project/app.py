from flask import Flask, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")

# Home page
@app.route("/")
def home():
    return '''
    <h2>Student Performance Prediction</h2>
    <form action="/predict" method="post">
        Attendance (%): <input type="text" name="attendance"><br><br>
        Study Hours: <input type="text" name="study_hours"><br><br>
        Assignments Score: <input type="text" name="assignments"><br><br>
        <input type="submit" value="Predict Performance">
    </form>
    '''

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    attendance = float(request.form["attendance"])
    study_hours = float(request.form["study_hours"])
    assignments = float(request.form["assignments"])

    # Convert to DataFrame
    input_data = pd.DataFrame(
        [[attendance, study_hours, assignments]],
        columns=["attendance", "study_hours", "assignments"]
    )

    # Predict
    prediction = model.predict(input_data)[0]

    return f"<h3>Predicted Score: {prediction:.2f}</h3>"

# Run app
if __name__ == "__main__":
    app.run(debug=True)