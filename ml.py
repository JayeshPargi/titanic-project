
# IMPORT LIBRARIES


import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Preprocessing
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Evaluation
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    mean_squared_error
)

# Cross Validation
from sklearn.model_selection import cross_val_score

# Hyperparameter Tuning
from sklearn.model_selection import GridSearchCV


# LOAD DATASET


# Load dataset
# Replace path if needed

df = pd.read_csv("titanic.csv")


# BASIC DATA INSPECTION


print("\nFIRST 5 ROWS")
print(df.head())

print("\nDATASET INFO")
print(df.info())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nSTATISTICAL SUMMARY")
print(df.describe())


# EXPLORATORY DATA ANALYSIS (EDA)


# Survival count
sns.countplot(x='Survived', data=df)
plt.title('Survival Distribution')
plt.show()

# Age distribution
plt.hist(df['Age'].dropna(), bins=20)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# FEATURE ENGINEERING


# Family size feature
if 'SibSp' in df.columns and 'Parch' in df.columns:
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# Extract title from Name column
if 'Name' in df.columns:
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\\.', expand=False)


# REMOVE UNNECESSARY COLUMNS


columns_to_drop = [
    'PassengerId',
    'Name',
    'Ticket',
    'Cabin'
]

for col in columns_to_drop:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)


# HANDLE MISSING VALUES

# Numerical columns
num_cols = df.select_dtypes(include=np.number).columns

# Categorical columns
cat_cols = df.select_dtypes(exclude=np.number).columns

# Fill numerical missing values with mean
num_imputer = SimpleImputer(strategy='mean')
df[num_cols] = num_imputer.fit_transform(df[num_cols])

# Fill categorical missing values with most frequent value
cat_imputer = SimpleImputer(strategy='most_frequent')
df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])


# ENCODE CATEGORICAL VARIABLES


encoder = LabelEncoder()

for col in cat_cols:
    df[col] = encoder.fit_transform(df[col])


# DEFINE FEATURES AND TARGET

X = df.drop('Survived', axis=1)
y = df['Survived']

print("\nFINAL FEATURES")
print(X.columns)


# TRAIN TEST SPLIT


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# FEATURE SCALING


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# LOGISTIC REGRESSION



print("LOGISTIC REGRESSION")


log_model = LogisticRegression(max_iter=1000)

log_model.fit(X_train_scaled, y_train)

log_pred = log_model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, log_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, log_pred))

print("\nClassification Report")
print(classification_report(y_test, log_pred))


# KNN CLASSIFIER



print("KNN CLASSIFIER")


knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train_scaled, y_train)

knn_pred = knn.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, knn_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, knn_pred))

print("\nClassification Report")
print(classification_report(y_test, knn_pred))


# DECISION TREE



print("DECISION TREE")


# Hyperparameter tuning
params = {
    'max_depth': [3, 5, 7, 10],
    'min_samples_split': [2, 5, 10]
}

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    params,
    cv=5
)

grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)

best_tree = grid.best_estimator_

# Predictions

dt_pred = best_tree.predict(X_test)

print("Accuracy:", accuracy_score(y_test, dt_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, dt_pred))

print("\nClassification Report")
print(classification_report(y_test, dt_pred))


# RANDOM FOREST FEATURE IMPORTANCE



print("FEATURE IMPORTANCE")


rf = RandomForestClassifier(random_state=42)

rf.fit(X_train, y_train)

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf.feature_importances_
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

print(importance_df)

# Feature importance graph
plt.figure(figsize=(10, 6))
sns.barplot(
    x='Importance',
    y='Feature',
    data=importance_df
)
plt.title('Feature Importance')
plt.show()


# CROSS VALIDATION



print("CROSS VALIDATION")


cv_scores = cross_val_score(
    log_model,
    X_train_scaled,
    y_train,
    cv=5
)

print("Cross Validation Scores:", cv_scores)
print("Average CV Score:", cv_scores.mean())


# SAMPLE PREDICTIONS



print("SAMPLE PREDICTIONS")


print("Actual Values")
print(y_test.values[:10])

print("\nLogistic Regression Predictions")
print(log_pred[:10])

print("\nKNN Predictions")
print(knn_pred[:10])

print("\nDecision Tree Predictions")
print(dt_pred[:10])


# FINAL MODEL COMPARISON


results = {
    'Logistic Regression': accuracy_score(y_test, log_pred),
    'KNN': accuracy_score(y_test, knn_pred),
    'Decision Tree': accuracy_score(y_test, dt_pred)
}


print("MODEL COMPARISON")


for model, score in results.items():
    print(f"{model}: {score:.4f}")

