# TARDIS, analyse et prédiction des retards SNCF

Nettoyage des données de régularité SNCF, entraînement d'un modèle de prédiction des retards,
et restitution dans un dashboard Streamlit.

## Architecture

Pipeline en trois étapes, chacune produisant l'artefact utilisé par la suivante.

```text
dataset.csv
   │ tardis_eda.ipynb        nettoyage + features (year, month, route) + EDA
   ▼
cleaned_dataset.csv
   │ tardis_model.ipynb      one-hot encoding + RandomForest + MAE
   ▼
model.joblib  +  cleaned_dataset.csv
   │ tardis_dashboard.py     Streamlit, KPIs, graphiques, prédiction
   ▼
http://localhost:8501
```

| Fichier               | Rôle                                                            |
| --------------------- | --------------------------------------------------------------- |
| `tardis_eda.ipynb`    | Nettoyage, feature engineering, analyse exploratoire            |
| `tardis_model.ipynb`  | Entraînement du `RandomForestRegressor` et export du modèle     |
| `tardis_dashboard.py` | Dashboard Streamlit                                             |
| `requirements.txt`    | Dépendances Python                                              |
| `Dockerfile`          | Image Docker du dashboard (port 8501)                           |

Le modèle est exporté sous forme de dict `{model, columns, target}`. Les colonnes attendues
sont sauvegardées pour que le dashboard reconstruise une entrée alignée sur l'entraînement.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows, .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Utilisation

1. `jupyter lab` puis exécuter `tardis_eda.ipynb`, ce qui génère `cleaned_dataset.csv`
2. Exécuter `tardis_model.ipynb`, ce qui génère `model.joblib`
3. `streamlit run tardis_dashboard.py`, dashboard disponible sur `http://localhost:8501`

## Docker

```bash
docker build -t tardis .
docker run -p 8501:8501 tardis
```

## Dashboard

KPIs (trajets, retard moyen/médian, taux d'annulation), distribution des retards (P1 à P99),
top 10 des routes les plus en retard, évolution mensuelle, causes de retard, et prédiction
pour un couple gare de départ / gare d'arrivée.

Filtres disponibles sur le Service, la Gare de départ, la Gare d'arrivée et l'Année.

## Notes

* `*.csv`, `*.joblib` et `*.pkl` sont ignorés par Git (artefacts régénérables).
  Pour forcer le suivi, `git add -f model.joblib`
* `model.joblib not found`, il faut exécuter `tardis_model.ipynb`
* Dashboard vide, il faut élargir les filtres dans la sidebar

---

Projet réalisé dans le cadre de mes études, durant mon année à **Epitech Paris**.
