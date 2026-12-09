
import pandas as pd
import joblib
from pathlib import Path
from preprocessing import FeatureEngineer

model_path = Path(__file__).parent / 'breast_cancer_model.pkl'

model = joblib.load(model_path)

features = [
    'Clump_thickness',
    'Uniformity_of_cell_size',
    'Uniformity_of_cell_shape',
    'Marginal_adhesion',
    'Single_epithelial_cell_size',
    'Bare_nuclei',
    'Bland_chromatin',
    'Normal_nucleoli',
    'Mitoses'
]

values = []

print("Breast Cancer Prediction System")
print("Enter feature values between 1 and 10.")

for feature in features:
    while True:
        try:
            value = int(input(f"Enter {feature}: "))

            if 1 <= value <= 10:
                values.append(value)
                break

            print("Enter a value between 1 and 10.")

        except ValueError:
            print("Enter a valid integer.")

new_data = pd.DataFrame(
    [values],
    columns=features
)

prediction = model.predict(new_data)[0]
probability = model.predict_proba(new_data)[0][1]

if prediction == 0:
    print("\nPrediction: Benign")
else:
    print("\nPrediction: Malignant")

print(f"Malignant Probability: {probability:.2%}")

print("Educational use only. Not a medical diagnosis.")
