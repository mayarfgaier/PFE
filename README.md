# Manpower — Prédiction du risque de rupture de contrat intérimaire

## Prérequis
- Python 3.10+
- pip

## Installation

```bash
pip install -r requirements.txt
```

## Étapes d'exécution

1. Générer les données BRUTES simulant un export réel du SI Manpower (3 fichiers Excel, avec doublons, valeurs manquantes, valeurs aberrantes, incohérences de saisie, références orphelines) :
```bash
python generate_data_raw.py
```
Crée `clients.xlsx`, `interimaires.xlsx`, `contrats.xlsx` (62 450 contrats bruts).

2. Nettoyer, dédupliquer, traiter les valeurs aberrantes et joindre les 3 tables :
```bash
python clean_data.py
```
Crée `contrats_manpower.csv` (dataset propre, ~61 700 lignes) et `journal_nettoyage.txt` (traçabilité de chaque opération de nettoyage, à reprendre dans le mémoire section "Manipulation des tables et analyse").

3. Entraîner les modèles (Random Forest + Régression Logistique baseline) :
```bash
python train_model.py
```
Crée `model_rf.joblib`, `model_logreg.joblib`, `metrics_summary.csv`.

4. Lancer l'application :
```bash
streamlit run app.py
```
Accessible sur http://localhost:8501

## Architecture des données (modèle relationnel simulant le SI Manpower)
- **clients.xlsx** : référentiel client (154 lignes brutes → 150 après nettoyage) : secteur, taille, taux de turnover historique, ville, date de création du compte.
- **interimaires.xlsx** : référentiel intérimaire (9015 lignes brutes → 9000 après nettoyage) : âge, ancienneté, historique de missions/ruptures/absences.
- **contrats.xlsx** : table de faits, grand volume (62 450 lignes brutes → 61 665 après nettoyage), clé étrangère vers `client_id` et `interimaire_id`.

### Anomalies volontairement injectées (à documenter dans le mémoire)
- Valeurs manquantes (taux variables selon les colonnes, ~2-4%)
- Doublons exacts (ré-export du SI) et quasi-doublons (même `contrat_id`, valeur modifiée)
- Valeurs aberrantes (salaire négatif ou à 999€, distance à 50 000 km, durée à 0 ou négative, âge à 999 ou -5 ans, taux de turnover client >100%)
- Références orphelines (`client_id` inexistant dans le référentiel client)
- Incohérences de saisie texte (casse, espaces, formats de date hétérogènes `%Y-%m-%d` / `%d/%m/%Y` / `%d-%m-%Y`)

Le détail du traitement de chaque anomalie (méthode IQR pour les outliers, imputation par médiane/mode, règles de déduplication) est dans `clean_data.py` et tracé dans `journal_nettoyage.txt`.

## Contenu de l'application

- **Vue d'ensemble** : liste des contrats avec score de risque, filtres par secteur/client/niveau de risque.
- **Scorer un nouveau contrat** : formulaire de saisie d'un contrat fictif, calcul du score, explication SHAP des facteurs de risque, recommandation d'action.
- **Performance du modèle** : accuracy, precision, recall, ROC AUC, comparaison avec la régression logistique, comparaison des temps de requête (table optimisée vs non optimisée).

## Identifiants de test
Aucune authentification n'est requise dans cette version (application de démonstration locale).
Pour un déploiement en production, prévoir une authentification (ex. Streamlit Authenticator) avant mise en ligne publique.

## Déploiement public (gratuit)
Le moyen le plus simple est **Streamlit Community Cloud** :
1. Pousser ce dossier sur un dépôt GitHub public.
2. Se connecter sur https://streamlit.io/cloud avec ce dépôt.
3. Définir `app.py` comme fichier principal.
4. L'URL publique est générée automatiquement (à inclure dans le mémoire).

## Structure des fichiers
```
manpower_project/
├── generate_data_raw.py    # génération des 3 fichiers Excel BRUTS (avec anomalies)
├── clean_data.py            # ETL : nettoyage, dédoublonnage, traitement outliers, jointures
├── train_model.py           # entraînement et évaluation des modèles
├── app.py                   # application Streamlit (front + back)
├── clients.xlsx              # données brutes clients
├── interimaires.xlsx         # données brutes intérimaires
├── contrats.xlsx              # données brutes contrats (grand volume)
├── contrats_manpower.csv    # dataset propre après ETL (utilisé par le modèle)
├── journal_nettoyage.txt    # traçabilité des opérations de nettoyage
├── model_rf.joblib          # modèle Random Forest entraîné
├── model_logreg.joblib      # modèle de régression logistique (baseline)
├── metrics_summary.csv      # métriques de performance
├── requirements.txt
└── README.md
```
