# 💳 Credit Card Fraud Detection (EDA + ML Model)

This project performs **Exploratory Data Analysis (EDA)**, **Train–Test Split**, **Scaling**, and **Model Training** on a credit card fraud dataset.  
The goal is to classify whether a transaction is **fraud** or **non-fraud**.

---

## 🚀 Project Features

✔ Performed EDA (class imbalance, correlation, distributions)  
✔ Applied preprocessing (scaling, cleaning, feature selection)  
✔ Split dataset using `train_test_split`  
✔ Trained ML models (Logistic Regression / Random Forest / Any model you used)  
✔ Evaluated using Accuracy, Precision, Recall, F1-Score (fraud detection must focus on Recall)  
✔ Handled imbalanced dataset (if SMOTE/oversampling used, mention it)  
✔ Full Jupyter Notebook included  

---

## 📌 Files Included

- **Credit card fraud detection notebook**  
  /Credit card fraud detection project.ipynb`  
- Preprocessed dataset (if generated)  
- Model training code  
- Visualizations  

---

## 🧠 Workflow

### 1️⃣ Data Loading  
Pandas used to load the dataset and inspect rows/columns.

### 2️⃣ EDA (Exploratory Data Analysis)
- Class imbalance visualization  
- Distribution of Amount, Time  
- Fraud vs Non-fraud comparisons  
- Correlation heatmap  
- Outlier analysis  

### 3️⃣ Preprocessing
- Scaling numerical columns (StandardScaler)  
- Handling imbalance (if used SMOTE / undersampling)  
- Feature selection (optional)  

### 4️⃣ Train–Test Split
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
