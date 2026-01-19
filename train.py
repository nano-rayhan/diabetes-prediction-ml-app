import pandas as pd
import numpy as np
import pickle

# Sklearn preprocessing

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Regression model
from xgboost import XGBClassifier



# Metrices

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

import warnings
warnings.filterwarnings('ignore')



# ================
# 1. Data Loading
# ================

df = pd.read_csv('diabetes.csv')

# Seperate sample and Features
X = df.drop(columns='Outcome', axis=1)
y = df['Outcome']



# ===============================================
# 2 & 3 ( Data Preprocessing & Pipeline Creation )
# ===============================================



# Pipeline
transformer1 = Pipeline(
    [
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ]
)

# preprocessor 
preprocessor = ColumnTransformer(
    transformers=[
        ('transform', transformer1, X.columns)
    ]
)

# split data set train test part
X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=.2, random_state=42, stratify=y)



# ==========================
# 4. Primary Model Selection
# ==========================



xgb_clf = XGBClassifier(
    n_estimators = 200,
    max_depth=3,
    learning_rate = 0.1,
    eval_metrix = 'logloss',
    subsample=.8,
    colsample_bytree = 1.0,
    Objective='binary:Logistic'
)


# ==================
# 5. Model Training
# ==================

model_pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('model',xgb_clf)
])


model_pipe.fit(X_train, y_train)

with open('diabetes.pkl', 'wb') as f:
    pickle.dump(model_pipe, f)
