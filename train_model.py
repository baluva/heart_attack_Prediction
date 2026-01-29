"""
Heart Disease Prediction - avec nettoyage des données
Dataset: heart_attack_prediction_dataset.csv
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("🫀 PRÉDICTION D'ATTAQUE CARDIAQUE")
print("=" * 60)

# 1. CHARGEMENT
df = pd.read_csv('heart_attack_prediction_dataset.csv')
print(f"\n📂 Dataset brut: {df.shape[0]} lignes, {df.shape[1]} colonnes")

# 2. NETTOYAGE DES DONNÉES
print("\n🧹 Nettoyage des données...")

# Supprimer Patient ID
df = df.drop('Patient ID', axis=1)

# Extraire pression systolique/diastolique
df[['Systolic_BP', 'Diastolic_BP']] = df['Blood Pressure'].str.split('/', expand=True).astype(float)
df = df.drop('Blood Pressure', axis=1)

# Supprimer doublons
initial = len(df)
df = df.drop_duplicates()
print(f"   - Doublons supprimés: {initial - len(df)}")

# Supprimer valeurs aberrantes
df = df[(df['Age'] >= 18) & (df['Age'] <= 100)]
df = df[(df['Cholesterol'] >= 100) & (df['Cholesterol'] <= 500)]
df = df[(df['Heart Rate'] >= 40) & (df['Heart Rate'] <= 200)]
df = df[(df['BMI'] >= 15) & (df['BMI'] <= 50)]
df = df[(df['Systolic_BP'] >= 80) & (df['Systolic_BP'] <= 200)]
df = df[(df['Diastolic_BP'] >= 50) & (df['Diastolic_BP'] <= 120)]

print(f"   - Après nettoyage: {len(df)} lignes")

# Encoder les variables catégorielles
le_sex = LabelEncoder()
le_diet = LabelEncoder()
df['Sex'] = le_sex.fit_transform(df['Sex'])
df['Diet'] = le_diet.fit_transform(df['Diet'])

# Garder seulement les features médicalement pertinentes
features = ['Age', 'Sex', 'Cholesterol', 'Heart Rate', 'Diabetes', 'Family History',
            'Smoking', 'Obesity', 'Previous Heart Problems', 'Stress Level',
            'BMI', 'Triglycerides', 'Systolic_BP', 'Diastolic_BP', 
            'Exercise Hours Per Week', 'Sleep Hours Per Day', 'Diet']

X = df[features]
y = df['Heart Attack Risk']

print(f"\n📊 Distribution cible:")
print(f"   - Pas de risque: {(y==0).sum()} ({(y==0).mean()*100:.1f}%)")
print(f"   - Risque: {(y==1).sum()} ({(y==1).mean()*100:.1f}%)")

# 3. SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. MODÈLE
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', GradientBoostingClassifier(random_state=42))
])

param_grid = {
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [3, 5],
    'classifier__learning_rate': [0.05, 0.1]
}

print("\n🔍 Entraînement...")
grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
grid.fit(X_train, y_train)

# 5. ÉVALUATION
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print(f"\n📊 Résultats:")
print(f"   Accuracy: {accuracy:.2%}")
print(f"   ROC-AUC:  {roc_auc:.2%}")
print(f"\n{classification_report(y_test, y_pred, target_names=['Sain', 'Risque'])}")

# 6. SAUVEGARDE
joblib.dump(best_model, 'heart_disease_model.joblib')
joblib.dump({
    'features': features,
    'accuracy': accuracy,
    'roc_auc': roc_auc,
    'le_sex': le_sex,
    'le_diet': le_diet
}, 'model_metadata.joblib')

print("✅ Modèle sauvegardé!")
