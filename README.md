# Bias Audit of a Loan Approval Algorithm

## 📌 Project Overview
This project focuses on identifying and reducing algorithmic bias in a machine learning classification model using IBM AI Fairness 360 (AIF360).

A Logistic Regression classifier is trained on a synthetic loan applicant dataset to examine demographic disparities between privileged and unprivileged groups.

## 🎯 Objectives
- Identify demographic bias in machine learning predictions.
- Measure fairness using Demographic Parity and Equalized Odds.
- Apply Reweighing to reduce bias.
- Apply Equalized Odds Post-processing.
- Use SHAP to explain individual model predictions.

## 🛠️ Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn
- IBM AI Fairness 360 (AIF360)
- SHAP
- Matplotlib

## ⚙️ Methodology

1. Generate a synthetic loan applicant dataset.
2. Train a Logistic Regression classification model.
3. Evaluate baseline model fairness.
4. Apply Reweighing as a preprocessing technique.
5. Apply Equalized Odds Post-processing.
6. Compare fairness metrics before and after mitigation.
7. Use SHAP for global and individual prediction explanations.

## 📊 Fairness Metrics
- **Statistical Parity Difference:** Measures differences in positive prediction rates between groups.
- **Disparate Impact:** Compares positive prediction rates across groups.
- **Equalized Odds:** Examines differences in True Positive Rates and False Positive Rates.
- **Average Odds Difference:** Measures average differences in TPR and FPR.

## 🔍 Explainable AI
SHAP (SHapley Additive exPlanations) is used to understand how individual features influence model predictions and explain why a loan application may be approved or rejected.

## 🚀 Installation

```bash
pip install numpy pandas scikit-learn aif360 shap matplotlib
```

## ▶️ How to Run
1. Clone this repository.
2. Install the required libraries.
3. Open `Bias_Audit_Case_Study.ipynb` in Jupyter Notebook or Google Colab.
4. Run all cells sequentially.

## 📁 Project Type
Machine Learning | Responsible AI | Algorithmic Fairness | Explainable AI

## 👨‍💻 Author
Devansh Srivastava

B.Tech CSE (AI) | KIET Group of Institutions
