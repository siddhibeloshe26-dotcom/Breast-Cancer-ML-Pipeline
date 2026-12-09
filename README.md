# Breast Cancer Prediction – End-to-End ML Pipeline

## Project Overview

This project is developed as Task 04 of the UpStartInterns Data Science and Machine Learning Internship.

The objective is to build a complete machine learning pipeline that predicts whether a breast tumour is benign or malignant.

## Dataset

- Wisconsin Breast Cancer (Original) Dataset
- Source: UCI Machine Learning Repository
- Dataset file: breast-cancer-wisconsin.data
- Original dataset size: 699 records
- Input features: 9
- Engineered features: 2
- Target: Benign or Malignant

Dataset source: https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Project Workflow

1. Load the raw dataset.
2. Split the data into training and testing sets.
3. Handle missing values.
4. Perform feature engineering.
5. Build a machine learning pipeline.
6. Perform hyperparameter tuning using GridSearchCV.
7. Apply five-fold stratified cross-validation.
8. Evaluate the model.
9. Perform error analysis.
10. Save the trained pipeline.
11. Predict new samples using a standalone program.

## Machine Learning Algorithm

Random Forest Classifier

## Model Evaluation

| Metric | Score |
|---|---|
| Accuracy | Enter actual score |
| Precision | Enter actual score |
| Recall | Enter actual score |
| F1 Score | Enter actual score |
| ROC-AUC | Enter actual score |

## Error Analysis

The model's incorrect predictions were examined using a confusion matrix and feature comparisons.

- False positives: Enter actual count
- False negatives: Enter actual count

Detailed incorrect predictions are available in error_analysis.csv.

## How to Run the Project

1. Clone or download this repository.
2. Open the project folder in a terminal.
3. Install dependencies using:

   `pip install -r requirements.txt`

4. Start Jupyter Notebook using:

   `jupyter notebook`

5. Open capstone.ipynb and run all cells.
6. Run the standalone prediction program using:

   `python predict.py`

## Assumptions and Limitations

The model assumes that the dataset labels are accurate and that the input measurements follow the original dataset format.

The dataset is limited and historical. The model has not been externally or clinically validated.

The prediction system is for educational purposes only and should not be used for medical diagnosis.

## Conclusion

This project demonstrates an end-to-end machine learning workflow, including preprocessing, feature engineering, model tuning, evaluation, error analysis and prediction.

## Author

Siddhi Sunil Beloshe

Data Science and Machine Learning Intern – UpStartInterns
