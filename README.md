# 🫀 Prédiction d'Attaque Cardiaque

Application de Machine Learning pour prédire le risque d'attaque cardiaque basée sur des données cliniques et de style de vie.

## 🎯 Fonctionnalités

- Pipeline ML complet (prétraitement, scaling, GridSearchCV)
- Modèle Gradient Boosting optimisé
- Interface web Streamlit interactive
- Dataset de 8764 patients

## 🛠️ Stack Technique

- Python
- Scikit-learn
- Pandas / NumPy
- Streamlit

## 🚀 Installation

```bash
pip install -r requirements.txt
```

## 📊 Utilisation

1. Entraîner le modèle:
```bash
python train_model.py
```

2. Lancer l'application:
```bash
streamlit run app.py
```

3. Ouvrir http://localhost:8501

## 📁 Structure

```
├── app.py                              # Application Streamlit
├── train_model.py                      # Pipeline d'entraînement
├── heart_attack_prediction_dataset.csv # Dataset
├── requirements.txt                    # Dépendances
└── README.md
```

## 👨‍💻 Auteur

Projet réalisé dans le cadre d'un projet de Machine Learning.

⚠️ *Cet outil est à but éducatif et ne remplace pas un avis médical.*
