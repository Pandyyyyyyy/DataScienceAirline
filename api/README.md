# API — Airline Satisfaction

## Prérequis
- Python 3.11+
- Avoir entraîné le modèle pour générer `model.pkl` et `artifacts/feature_columns.json`

## Lancer l’API
Depuis la racine du projet :

```bash
python -m pip install -r requirements.txt
python train_models.py
uvicorn api.main:app --reload
```

## Tester l’API rapidement (sans ouvrir de port)
Depuis la racine du projet :

```bash
python -m api.smoke_test
```

Le script valide :
- `GET /health`
- `GET /schema`
- `POST /predict`
- `POST /predict/supervised`
- `POST /predict/unsupervised`
- un cas invalide (`POST /predict/supervised` avec `{}` doit répondre `400`)

## Endpoints
- `GET /health`
- `POST /predict` (alias supervisé)
- `POST /predict/supervised`
- `POST /predict/unsupervised`

### Exemple /predict/supervised

```bash
curl -X POST "http://127.0.0.1:8000/predict/supervised" \
  -H "Content-Type: application/json" \
  -d '{"id":70172,"Gender":"Male","Customer Type":"Loyal Customer","Age":13,"Type of Travel":"Personal Travel","Class":"Eco Plus","Flight Distance":460,"Inflight wifi service":3,"Departure/Arrival time convenient":4,"Ease of Online booking":3,"Gate location":1,"Food and drink":5,"Online boarding":3,"Seat comfort":5,"Inflight entertainment":5,"On-board service":4,"Leg room service":3,"Baggage handling":4,"Checkin service":4,"Inflight service":5,"Cleanliness":5,"Departure Delay in Minutes":25,"Arrival Delay in Minutes":18}'
```

### Exemple /predict/unsupervised

```bash
curl -X POST "http://127.0.0.1:8000/predict/unsupervised" \
  -H "Content-Type: application/json" \
  -d '{"id":70172,"Gender":"Male","Customer Type":"Loyal Customer","Age":13,"Type of Travel":"Personal Travel","Class":"Eco Plus","Flight Distance":460,"Inflight wifi service":3,"Departure/Arrival time convenient":4,"Ease of Online booking":3,"Gate location":1,"Food and drink":5,"Online boarding":3,"Seat comfort":5,"Inflight entertainment":5,"On-board service":4,"Leg room service":3,"Baggage handling":4,"Checkin service":4,"Inflight service":5,"Cleanliness":5,"Departure Delay in Minutes":25,"Arrival Delay in Minutes":18}'
```
