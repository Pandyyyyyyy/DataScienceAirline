# DataScienceAirline

TP Data Science avec Python final

## 1: Contexte et problématique métier

Le contexte aérien est concurrentiel, les compagnies investissent pour améliorer l'expérience client. 

Pour cela il faut comprendre ce que les clients souhaitent, leurs niveau de satisfaction dépend d'un ensemble de facteurs comme les délais de vol, la qualité du service a bord ou encore le confort.

La problématique est la suivante : Comment une compagnie aérienne peut-elle prédire la satisfaction d’un passager à partir de ses caractéristiques de vol et de son expérience de service, afin d’identifier les facteurs les plus influents et d’orienter ses actions opérationnelles ?

Pour réaliser ce projet nous avons utilisé une base de donnée de Kaggle : 
🔗 Airline Passenger Satisfaction Dataset
Source : https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction

Volume des données : 
- 129 880 lignes 
- 24 colonnes

Types de données : 
- Variables catégorielles
- Variables numériques 
- Scores de satisfaction

Explication des données : 
1	id :	Identifiant unique du passager dans le dataset
2	Gender :	Genre du passager (Male / Female)
3	Customer Type :	Type de client (Loyal Customer = fidèle, Disloyal Customer = nouveau client)
4	Age :	Âge du passager
5	Type of Travel :	Motif du voyage (Business / Personal Travel)
6	Class :	Classe de voyage (Eco, Eco Plus, Business)
7	Flight Distance :	Distance du vol en miles
8	Inflight wifi service :	Qualité du Wi-Fi en vol (note de 0 à 5)
9	Departure/Arrival time convenient :	Commodité des horaires de départ/arrivée (note de 0 à 5)
10	Ease of Online booking :	Facilité de réservation en ligne (note de 0 à 5)
11	Gate location :	Accessibilité de la porte d’embarquement (note de 0 à 5)
12	Food and drink :	Qualité du service nourriture/boissons (note de 0 à 5)
13	Online boarding :	Qualité de l’embarquement en ligne (note de 0 à 5)
14	Seat comfort :	Confort du siège (note de 0 à 5)
15	Inflight entertainment :	Qualité du divertissement en vol (note de 0 à 5)
16	On-board service :	Qualité du service à bord (note de 0 à 5)
17	Leg room service :	Confort de l’espace pour les jambes (note de 0 à 5)
18	Baggage handling :	Qualité du traitement des bagages (note de 0 à 5)
19	Checkin service :	Qualité du service d’enregistrement (note de 0 à 5)
20	Inflight service :	Qualité générale du service en vol (note de 0 à 5)
21	Cleanliness :	Propreté générale (note de 0 à 5)
22	Departure Delay in Minutes :	Minutes de retard au départ
23	Arrival Delay in Minutes :	Minutes de retard à l’arrivée
24	Satisfaction :	Niveau de satisfaction (Satisfied / Neutral or dissatisfied)


Ce jeu de données est particulièrement adapté car :

- il est propre, volumineux et bien structuré
- il contient des variables variées permettant une analyse complète du parcours client
- il permet d’appliquer des modèles supervisés et non supervisés
- il correspond à un cas métier réaliste et exploitable dans l’industrie aérienne
- il est suffisamment riche pour une analyse d’importance de variables

## 2: Livrables

- eda.ipynb : notebook d’analyse exploratoire
- api/ : dossier API (FastAPI) avec endpoint predict
- model.pkl : modèle supervisé sauvegardé (rechargeable)
- Bonus : Docker (optionnel)

## 3: Installation & exécution (local)

### Prérequis

- Python 3.11+

### Installer les dépendances

```bash
python -m pip install -r requirements.txt
```

### Lancer l’EDA

Ouvrir eda.ipynb dans Jupyter / VS Code et exécuter les cellules.

### Entraîner / régénérer le modèle

```bash
python train_models.py
```

Artefacts générés :
- model.pk` (livrable)
- artifacts/model_supervised.pkl
- artifacts/model_unsupervised.pkl
- artifacts/metrics.json
- artifacts/feature_columns.json

### Lancer l’API

```bash
uvicorn api.main:app --reload
```

Puis :
- GET /health
- POST /predict (alias supervisé)
- POST /predict/supervised
- POST /predict/unsupervised

## 4: Nettoyage & préprocessing (choix + justifications)

Le préprocessing est encapsulé dans une pipeline scikit-learn

- Valeurs manquantes (numériques) : imputation par médiane  
  Justification : robuste aux distributions asymétriques et aux outliers (ex. retards).
- Valeurs manquantes (catégorielles) : imputation par modalité la plus fréquente**
  Justification : simple, stable et adapté à des variables à faible cardinalité.
- Encodage : One-Hot Encoding pour les variables catégorielles  
  Justification : compatible avec des modèles linéaires (logistic regression) et interprétable.
- Gestion catégories inconnues : handle_unknown="ignore"  
  Justification : un payload API peut contenir une catégorie jamais vue (robustesse en production).
- Normalisation / scaling : StandardScaler sur numériques  
  Justification : nécessaire/utile pour la stabilité et les performances des modèles sensibles à l’échelle (logistic regression, k-means).

## 5: Rôle de chaque modèle

### LogisticRegression (supervisé)

- But : prédire satisfaction (binaire) à partir des variables de vol et des scores de service.
- Principe : modèle linéaire qui calcule une probabilité d’être “satisfied” après encodage des catégories (One‑Hot) et normalisation.
- Intérêt : baseline rapide et relativement interprétable.

### RandomForestClassifier (supervisé)

- But : même objectif (prédire satisfaction) mais avec un modèle plus performant sur des relations complexes.
- Principe : ensemble de plusieurs arbres de décision (vote/agrégation) capable de capturer des effets non‑linéaires et des interactions (ex. retards × type de voyage).
- Intérêt : souvent meilleur en performance que la régression logistique.

### KMeans (non supervisé)

- But : segmenter les passagers en groupes homogènes (profils) sans utiliser la cible.
- Principe : regroupe les passagers en \(k\) clusters selon la distance aux centres (après preprocessing).
- Intérêt métier : aide à identifier des segments (ex. profils sensibles aux retards vs profils sensibles au confort) pour guider des actions opérationnelles.

## 6: Sauvegarde / rechargement

- Le modèle supervisé est sauvegardé en model.pkl (joblib) et rechargé par l’API.
- Le schéma de colonnes attendues est sauvegardé dans artifacts/feature_columns.json.

## 7: Déploiement (bonus Docker)

Voir Dockerfile. Exemple :

```bash
docker build -t airline-satisfaction .
docker run -p 8000:8000 airline-satisfaction
```

## 8: Analyse business : impact, limites, perspectives

### Impact métier

- Améliorer l’expérience client : repérer ce qui influence le plus la satisfaction (retards, confort, services) et agir en priorité.
- Mieux cibler les actions : utiliser la segmentation (clustering) pour adapter l’offre selon les profils de passagers.
- Suivre la qualité : surveiller des indicateurs (KPI) et estimer l’effet d’une amélioration sur la satisfaction.

### Limites

- Biais de mesure : les notes 0–5 sont subjectives et peuvent être influencées par l’humeur/attentes.
- Causalité : corrélation \(\neq\) causalité (un facteur “important” n’est pas forcément la cause principale).
- Données manquantes & outliers : retards extrêmes/valeurs manquantes peuvent impacter certaines analyses.
- Généralisation : dataset Kaggle ≠ contexte exact d’une compagnie réelle (saisonnalité, routes, politique commerciale…).

### Perspectives

- Tester des modèles non-linéaires (RandomForest, Gradient Boosting) et expliquer via permutation importance / SHAP.
- Ajouter des features d’interaction (retard × type de voyage, classe × confort) et des transformations robustes (log1p sur retards).
- Mettre en place un suivi post-déploiement (drift, recalibrage des probabilités, monitoring des performances).

