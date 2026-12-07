# 🎓 Student Dropout Prediction

Predicting which online learners are likely to **withdraw from a course**, so instructors can step in before it's too late.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

---

## 📌 Problem

Learning and training management systems (LMS/TMS) usually find out a student has dropped out only after it happens. Flagging at-risk students early lets instructors intervene, which raises completion rates and improves learning outcomes.

**Goal:** a binary classifier that predicts `dropout = 1` (final result is *Withdrawn*) from a student's demographics, assessment performance, and learning-platform activity.

Because missing an at-risk student costs more than sending an unnecessary check-in, the model is tuned for **recall**.

## 🏆 Results

All three models used a 0.3 decision threshold, chosen to favour recall. Scores are on a stratified 20% hold-out set (7,880 rows).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost** | **0.789** | **0.649** | 0.858 | **0.739** | **0.887** |
| Random Forest | 0.765 | 0.617 | 0.851 | 0.715 | 0.864 |
| Logistic Regression (balanced) | 0.756 | 0.604 | **0.859** | 0.709 | 0.851 |

XGBoost also held up under **5-fold stratified cross-validation** at its default 0.5 threshold, with a ROC-AUC of **0.889 ± 0.001** and an F1 of **0.725 ± 0.004**.

**What that means:** at the 0.3 threshold, the XGBoost model catches about **86% of students who go on to withdraw**.

## 🗂️ Dataset

The project uses the [Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open_dataset):

| File | Rows | Used for |
|---|---|---|
| `studentInfo.csv` | 32,593 | Demographics and the target (`final_result`) |
| `studentAssessment.csv` | 173,912 | Assessment scores and submission timing |
| `studentVle.csv` | 10,655,280 | Daily click activity on the learning platform |
| `studentRegistration.csv` | 32,593 | Registration timing |

> The CSVs are not included in this repo. Download OULAD and place the files in a `dataset/` folder next to the notebook.

## 🔧 Approach

1. **Cleaning.** Drop nulls and duplicates, keep the relevant columns, and build the target `dropout = (final_result == "Withdrawn")`.
2. **Feature engineering** (aggregated per student):
   - *Assessment:* average, max and min score, score standard deviation, number of assessments, last submission day
   - *Engagement:* total clicks, active days, first and last activity day, activity span, clicks per day
   - *Registration:* registration day and a `registered_late` flag
3. **EDA and preprocessing.** Log-transform the skewed features, winsorize outliers, drop features that are highly correlated with each other (|r| > 0.8), one-hot encode the categoricals, and standardize.
4. **Modeling.** Start with a Logistic Regression baseline, add class-weight tuning, then compare against Random Forest and XGBoost.
5. **Evaluation.** Precision/recall tables across thresholds, ROC curves, cross-validation, and false-negative error analysis.

## 💡 Key insights

- **Engagement drops before a student withdraws.** Declining platform activity, assessment inactivity and late registration were the strongest predictors, so instructors can watch for them as early warning signs.
- **Tuning the threshold matters more than switching models.** Lowering the cutoff from 0.5 to 0.3 raised XGBoost recall from **71% to 86%**, while precision fell from 73% to 65%. When missing an at-risk student is costly, the cutoff is a business decision, not just a modeling detail.
- **Class weighting is a cheap fix for imbalance.** Balanced Logistic Regression came within 0.04 ROC-AUC of XGBoost while staying fully interpretable.

## 📁 Repository structure

```
├── DROP_OUT_PRED.ipynb   # end-to-end notebook: cleaning → features → EDA → models → evaluation
├── requirements.txt
└── README.md
```

## ▶️ How to run

```bash
git clone https://github.com/NHDungxNo1/Dropout-Prediction.git
cd Dropout-Prediction
pip install -r requirements.txt
# download OULAD and put the four CSVs in ./dataset/
jupyter lab DROP_OUT_PRED.ipynb
```

## ⚠️ Limitations and next steps

- The data comes from one UK online university (OULAD), so results may not carry over to other schools or in-person courses.
- Features are aggregated over the whole course. **Next:** predict at fixed checkpoints (e.g., week 4 and week 8) so warnings come earlier.
- **Next:** SHAP values for per-student explanations, and a simple dashboard that lists flagged students for instructors.

## 👤 Author

**Vincent (Dung Hoang) Ngo**, Data Science & Finance, Arizona State University
[LinkedIn](http://linkedin.com/in/hoangdungngo) · [GitHub](https://github.com/NHDungxNo1)
