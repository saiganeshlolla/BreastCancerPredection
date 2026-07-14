from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model (Ensure this path is correct relative to where you run the script)
model = joblib.load("models/random_forest.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict")
def predict_page():
    # Make sure your HTML file is named exactly "predict.html"
    return render_template("predict.html")

@app.route("/prediction", methods=["POST"])
def prediction():
    try:
        # Safe extraction: .get('key', default_value) prevents crashing if the HTML misses a field
        input_data = pd.DataFrame([{
            "Age at Diagnosis": float(request.form.get("age", 0.0)),
            "Type of Breast Surgery": int(request.form.get("surgery", 0)),
            "Cancer Type": int(request.form.get("cancer_type", 0)),
            "Cancer Type Detailed": int(request.form.get("cancer_detail", 0)),
            "Cellularity": int(request.form.get("cellularity", 0)),
            "Chemotherapy": int(request.form.get("chemotherapy", 0)),
            "Pam50 + Claudin-low subtype": int(request.form.get("pam50", 0)),
            "Cohort": float(request.form.get("cohort", 1.0)),
            "ER status measured by IHC": int(request.form.get("er_ihc", 0)),
            "ER Status": int(request.form.get("er_status", 0)),
            "Neoplasm Histologic Grade": float(request.form.get("grade", 0.0)),
            "HER2 status measured by SNP6": int(request.form.get("her2_snp", 0)),
            "HER2 Status": int(request.form.get("her2_status", 0)),
            "Tumor Other Histologic Subtype": int(request.form.get("tumor_subtype", 0)),
            "Hormone Therapy": int(request.form.get("hormone", 0)),
            "Inferred Menopausal State": int(request.form.get("menopause", 0)),
            "Integrative Cluster": int(request.form.get("cluster", 0)),
            "Primary Tumor Laterality": int(request.form.get("laterality", 0)),
            "Lymph nodes examined positive": float(request.form.get("lymph_nodes", 0.0)),
            "Mutation Count": float(request.form.get("mutation", 0.0)),
            "Nottingham prognostic index": float(request.form.get("npi", 0.0)),
            "Oncotree Code": int(request.form.get("oncotree", 0)),
            "PR Status": int(request.form.get("pr", 0)),
            "Radio Therapy": int(request.form.get("radiotherapy", 0)),
            "Sex": int(request.form.get("sex", 0)), # Assuming 0 for Female
            "3-Gene classifier subtype": int(request.form.get("gene", 0)),
            "Tumor Size": float(request.form.get("tumor_size", 0.0)),
            "Tumor Stage": float(request.form.get("tumor_stage", 0.0))
        }])

        # Make prediction
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)
        
        # Calculate confidence
        confidence = round(max(probability[0]) * 100, 2)

        # Interpret results
        if prediction[0] == 1:
            result = "Deceased"
            recommendation = "High risk. Clinical follow-up is recommended."
        else:
            result = "Living"
            recommendation = "Continue regular monitoring."

        return render_template (
    "predict.html",
    prediction=result,
    confidence=confidence,
    recommendation=recommendation
   
)
    except Exception as e:
        # If an error happens (like a model loading issue or calculation error), show it safely
        return f"An error occurred during prediction: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)