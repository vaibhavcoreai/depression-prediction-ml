# Depression Severity Prediction using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-orange.svg)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

## 📌 Project Overview
This project focuses on predicting the severity of depression based on the **PHQ-9 (Patient Health Questionnaire)** framework along with demographic and lifestyle factors. It was developed as part of a **BSc Data Science - 2nd Year Project**.

The system utilizes multiple Machine Learning models to classify individuals into four severity levels:
- **Minimal**
- **Mild**
- **Moderate**
- **Severe**

## 📊 Dataset Description
The model uses a simulated dataset inspired by clinical PHQ-9 standards, incorporating the following features:

### 1. PHQ-9 Clinical Indicators
- **Little Interest**: Little interest or pleasure in doing things.
- **Feeling Down**: Feeling down, depressed, or hopeless.
- **Sleep Problems**: Trouble falling/staying asleep or sleeping too much.
- **Low Energy**: Feeling tired or having little energy.
- **Appetite Change**: Poor appetite or overeating.
- **Feeling Bad**: Feeling bad about yourself (failure, letting family down).
- **Concentration Issues**: Trouble concentrating on things (reading, TV).
- **Psychomotor Change**: Moving/speaking slowly or being fidgety/restless.
- **Self-Harm Thoughts**: Thoughts that you would be better off dead.

### 2. Demographic & Lifestyle Features
- **Age & Gender**
- **Employment Status** (Employed, Student, Unemployed, Retired)
- **Sleep Hours**: Average hours of sleep per night.
- **Social Isolation**: Scale of 1 (Social) to 5 (Isolated).
- **Past Trauma & Family History**: Binary indicators.
- **Exercise Frequency**: Days per week.
- **Alcohol Consumption**: Categorical units per week.

## 🛠️ Methodology

### Preprocessing
- **Label Encoding**: Categorical features like Gender and Employment Status were encoded.
- **Standard Scaling**: Feature scaling was applied to ensure uniform contribution from all numerical inputs.
- **Stratified Splitting**: 80-20 train-test split with stratification to maintain class balance.

### Machine Learning Models
Four high-performing classifiers were implemented and compared:
1. **Gradient Boosting Classifier** (Top Performer)
2. **Support Vector Machine (SVM)**
3. **Logistic Regression**
4. **Decision Tree**

## 📈 Performance & Results
Models were evaluated using **Cross-Validation Accuracy**, **Test Accuracy**, and **ROC-AUC scores (One-vs-Rest)**.

| Model | Test Accuracy | ROC-AUC |
| :--- | :---: | :---: |
| Gradient Boosting | ~94%+ | ~0.98 |
| SVM | ~92%+ | ~0.97 |
| Logistic Regression | ~90%+ | ~0.96 |
| Decision Tree | ~88%+ | ~0.92 |

> [!NOTE]
> Gradient Boosting consistently emerged as the most robust model, showing high sensitivity across all severity classes.

## 🚀 How to Run
1. **Clone the repository:**
   ```bash
   git clone https://github.com/vaibhavcoreai/depression-prediction-ml.git
   cd depression-prediction-ml
   ```

2. **Install Dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

3. **Execute the Script:**
   ```bash
   python depression_severity_prediction.py
   ```

## 🖼️ Visualizations
The script generates several insights:
- **Feature Correlation Heatmap**
- **Class Distribution Analysis**
- **ROC Curves for multi-class evaluation**
- **Feature Importance (Gradient Boosting)**

## 👤 Author
- **Vaibhav**
- BSc Data Science - 2nd Year Project

---
*Disclaimer: This project uses simulated data for educational purposes and should not be used as a professional medical diagnostic tool.*
