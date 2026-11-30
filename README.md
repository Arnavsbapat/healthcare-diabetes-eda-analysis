# 🩺 Healthcare Diabetes Prediction: EDA & Machine Learning

An end-to-end exploratory data analysis (EDA) and classification project that predicts whether a patient has diabetes from basic demographic and clinical features. Five models are trained and compared: Logistic Regression, Random Forest, XGBoost, LightGBM and CatBoost.

## 📌 Project Overview

| | |
|---|---|
| **Goal** | Predict diabetes (`0` = No, `1` = Yes) from patient health data |
| **Dataset** | Diabetes Prediction Dataset (100,000 patient records, 9 columns) |
| **Task** | Binary classification on an imbalanced dataset (91.5% negative, 8.5% positive) |
| **Notebook** | `Healtcare_Diabaties_EDA_Analysis.ipynb` |

## 📊 Dataset

The dataset lives in the `data/` folder as `diabetes_prediction_dataset.csv` (see [`data/README.md`](data/README.md)).

| Column | Type | Description |
|---|---|---|
| `gender` | Categorical | Female / Male / Other |
| `age` | Numerical | Age of the patient in years |
| `hypertension` | Binary | 1 if the patient has hypertension |
| `heart_disease` | Binary | 1 if the patient has heart disease |
| `smoking_history` | Categorical | never / current / former / ever / not current / No Info |
| `bmi` | Numerical | Body Mass Index |
| `HbA1c_level` | Numerical | Average blood sugar level over about 3 months |
| `blood_glucose_level` | Numerical | Blood glucose level at the time of the record |
| `diabetes` | **Target** | 0 = No diabetes, 1 = Diabetes |

**Data quality:** no missing values, 3,854 duplicate rows, and a class split of 91,500 negative to 8,500 positive.

## 🔍 What the notebook covers

1. **Data quality checks**: missing values, duplicates, target distribution, feature cardinality
2. **Univariate analysis**: histograms with KDE for age, BMI, HbA1c and blood glucose, plus gender and smoking-history distributions
3. **Bivariate analysis**: age vs BMI scatter plot and box plots of clinical markers by diabetes status
4. **Preprocessing**: one-hot encoding of `gender` and `smoking_history`, and a stratified 80/20 train/test split (`random_state=42`)
5. **Modelling**: training and evaluation of five classifiers with accuracy, F1, ROC-AUC and 5-fold cross-validation
6. **Comparison**: performance bar charts, cross-validation plot and ROC curves for all models

## 🏆 Results

Evaluated on the held-out test set (20,000 samples):

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.9600 | 0.7294 | 0.9625 |
| Random Forest | 0.9700 | 0.7966 | 0.9605 |
| **XGBoost** | **0.9723** | **0.8094** | **0.9799** |
| LightGBM | 0.9716 | 0.8049 | 0.9791 |
| CatBoost | 0.9718 | 0.8067 | 0.9794 |

XGBoost performs best overall, with LightGBM and CatBoost very close behind. Because the classes are imbalanced, F1 and ROC-AUC are more informative than accuracy alone.

## 🛠️ Tech Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · XGBoost · LightGBM · CatBoost · Jupyter

## 🚀 Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/Arnavsbapat/healthcare-diabetes-eda-analysis.git
cd healthcare-diabetes-eda-analysis

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the notebook
jupyter notebook Healtcare_Diabaties_EDA_Analysis.ipynb
```

> **Note:** the notebook was written in Google Colab and reads the data from `/content/diabetes_prediction_dataset.csv`. When running locally, change that line to:
> ```python
> df = pd.read_csv("data/diabetes_prediction_dataset.csv")
> ```

## 📁 Project Structure

```
├── data/
│   ├── README.md                          # Dataset description
│   └── diabetes_prediction_dataset.csv    # Dataset (add your file here)
├── Healtcare_Diabaties_EDA_Analysis.ipynb # Main analysis notebook
├── requirements.txt
├── .gitignore
└── README.md
```

## 🔮 Future Improvements

- Remove duplicate rows and re-evaluate the models
- Handle class imbalance (class weights, SMOTE) and tune the decision threshold
- Hyperparameter tuning with `GridSearchCV` / Optuna
- Feature importance and SHAP explanations
- Report precision and recall, not only F1 and ROC-AUC
- Wrap the best model in a small web app (Streamlit / Flask)

## ⚠️ Disclaimer

This project is for educational purposes only. It is not a medical tool and must not be used for real diagnosis.

## 👤 Author

**Arnav Bapat**
B.Tech Computer Engineering, MIT Academy of Engineering, Pune

---
⭐ If you found this project useful, consider giving it a star!
