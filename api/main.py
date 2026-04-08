from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from joblib import load


ROOT = Path(__file__).resolve().parents[1]
SUPERVISED_MODEL_PATH = ROOT / "artifacts" / "model_supervised.pkl"
UNSUPERVISED_MODEL_PATH = ROOT / "artifacts" / "model_unsupervised.pkl"
LEGACY_MODEL_PATH = ROOT / "model.pkl"
FEATURES_PATH = ROOT / "artifacts" / "feature_columns.json"
UI_SCHEMA_PATH = ROOT / "artifacts" / "ui_schema.json"


app = FastAPI(title="Airline Satisfaction API", version="1.0.0")


def _load_ui_schema() -> dict:
    if not UI_SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Missing UI schema file: {UI_SCHEMA_PATH}. Run training first.")
    return json.loads(UI_SCHEMA_PATH.read_text(encoding="utf-8"))


@app.get("/schema")
def schema() -> dict:
    """
    Schéma UI (catégories et stats numériques) généré à l'entraînement.
    """
    try:
        return _load_ui_schema()
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """
<!doctype html>
<html lang="fr">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Airline Satisfaction — Predict</title>
    <style>
      body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; max-width: 980px; }
      textarea { width: 100%; min-height: 180px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; padding: 12px; }
      .row { display: flex; gap: 16px; align-items: center; margin: 12px 0; }
      button { padding: 10px 14px; cursor: pointer; }
      pre { background: #0b1020; color: #e6e6e6; padding: 12px; overflow: auto; }
      .hint { color: #555; font-size: 14px; }
      code { background: #f3f4f6; padding: 2px 6px; border-radius: 6px; }
      .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px 16px; }
      .field { display: flex; flex-direction: column; gap: 6px; }
      label { font-size: 13px; color: #222; }
      input, select { padding: 8px 10px; font-size: 14px; }
      .panel { border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px; background: #fafafa; }
      .tabs { display: flex; gap: 8px; margin: 12px 0; }
      .tab { padding: 8px 10px; border: 1px solid #e5e7eb; background: #fff; border-radius: 8px; cursor: pointer; }
      .tab.active { border-color: #111827; }
    </style>
  </head>
  <body>
    <h2>Prédire la satisfaction</h2>
    <p class="hint">
      Utilise le <b>formulaire</b> (listes déroulantes + champs numériques) puis clique <b>Predict</b>.
      En option, tu peux toujours utiliser <code>/docs</code>.
    </p>

    <div class="tabs">
      <button class="tab active" id="tab-form" type="button">Formulaire</button>
      <button class="tab" id="tab-json" type="button">JSON (avancé)</button>
    </div>

    <div id="form-panel" class="panel">
      <div id="form" class="grid"></div>
    </div>

    <div id="json-panel" class="panel" style="display:none;">
      <div class="hint">Tu peux modifier directement le JSON envoyé aux endpoints.</div>
      <textarea id="payload">{}</textarea>
    </div>

    <div class="row">
      <label for="model-select">Modèle :</label>
      <select id="model-select">
        <option value="supervised">Supervisé (/predict/supervised)</option>
        <option value="unsupervised">Non supervisé (/predict/unsupervised)</option>
      </select>
      <button id="btn">Predict</button>
      <span id="status" class="hint"></span>
    </div>

    <h3>Résultat</h3>
    <pre id="out">{}</pre>

    <script>
      const btn = document.getElementById('btn');
      const status = document.getElementById('status');
      const out = document.getElementById('out');
      const payloadEl = document.getElementById('payload');
      const formEl = document.getElementById('form');
      const formPanel = document.getElementById('form-panel');
      const jsonPanel = document.getElementById('json-panel');
      const tabForm = document.getElementById('tab-form');
      const tabJson = document.getElementById('tab-json');
      const modelSelect = document.getElementById('model-select');

      function setActiveTab(which) {
        if (which === 'form') {
          tabForm.classList.add('active');
          tabJson.classList.remove('active');
          formPanel.style.display = '';
          jsonPanel.style.display = 'none';
        } else {
          tabJson.classList.add('active');
          tabForm.classList.remove('active');
          jsonPanel.style.display = '';
          formPanel.style.display = 'none';
        }
      }

      tabForm.onclick = () => setActiveTab('form');
      tabJson.onclick = () => setActiveTab('json');

      let uiSchema = null;

      function addField(labelText, inputEl) {
        const wrap = document.createElement('div');
        wrap.className = 'field';
        const label = document.createElement('label');
        label.textContent = labelText;
        wrap.appendChild(label);
        wrap.appendChild(inputEl);
        formEl.appendChild(wrap);
      }

      function buildPayloadFromForm() {
        const payload = {};
        const inputs = formEl.querySelectorAll('[data-col]');
        inputs.forEach(el => {
          const col = el.getAttribute('data-col');
          if (!col) return;
          if (el.tagName === 'SELECT') {
            payload[col] = el.value;
          } else {
            const v = el.value;
            payload[col] = v === '' ? null : Number(v);
          }
        });
        // keep id optional
        return payload;
      }

      async function init() {
        status.textContent = 'Chargement du formulaire...';
        try {
          const r = await fetch('/schema');
          uiSchema = await r.json();
          if (!r.ok) throw new Error(JSON.stringify(uiSchema));

          formEl.innerHTML = '';

          // Catégorielles: selects
          const cats = (uiSchema.categorical || {});
          Object.keys(cats).sort().forEach(col => {
            const sel = document.createElement('select');
            sel.setAttribute('data-col', col);
            const opts = cats[col].options || [];
            opts.forEach(v => {
              const o = document.createElement('option');
              o.value = v;
              o.textContent = v;
              sel.appendChild(o);
            });
            addField(col, sel);
          });

          // Numériques: number inputs (default = median)
          const nums = (uiSchema.numeric || {});
          Object.keys(nums).sort().forEach(col => {
            const inp = document.createElement('input');
            inp.type = 'number';
            inp.step = 'any';
            inp.min = String(nums[col].min);
            inp.max = String(nums[col].max);
            inp.value = String(nums[col].median);
            inp.setAttribute('data-col', col);
            addField(col, inp);
          });

          // Also set JSON panel initial value
          payloadEl.value = JSON.stringify(buildPayloadFromForm(), null, 2);
          status.textContent = '';
        } catch (e) {
          status.textContent = 'Erreur chargement schema: ' + e.message;
        }
      }

      init();

      btn.onclick = async () => {
        status.textContent = '';
        out.textContent = '{}';
        let payload = null;
        if (jsonPanel.style.display === 'none') {
          payload = buildPayloadFromForm();
          payloadEl.value = JSON.stringify(payload, null, 2);
        } else {
          try {
            payload = JSON.parse(payloadEl.value);
          } catch (e) {
            status.textContent = 'JSON invalide: ' + e.message;
            return;
          }
        }
        btn.disabled = true;
        status.textContent = 'Prédiction en cours...';
        try {
          const endpoint = modelSelect.value === 'unsupervised' ? '/predict/unsupervised' : '/predict/supervised';
          const r = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
          });
          const text = await r.text();
          try {
            out.textContent = JSON.stringify(JSON.parse(text), null, 2);
          } catch {
            out.textContent = text;
          }
          status.textContent = r.ok ? 'OK' : ('Erreur HTTP ' + r.status);
        } catch (e) {
          status.textContent = 'Erreur: ' + e.message;
        } finally {
          btn.disabled = false;
        }
      };
    </script>
  </body>
</html>
"""


def _load_feature_columns() -> list[str]:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Missing feature schema file: {FEATURES_PATH}. Run training first."
        )
    return json.loads(FEATURES_PATH.read_text(encoding="utf-8"))


def _load_model(model_type: str):
    if model_type == "supervised":
        if SUPERVISED_MODEL_PATH.exists():
            return load(SUPERVISED_MODEL_PATH)
        if LEGACY_MODEL_PATH.exists():
            return load(LEGACY_MODEL_PATH)
        raise FileNotFoundError(
            f"Missing supervised model file: {SUPERVISED_MODEL_PATH} or {LEGACY_MODEL_PATH}. Run training first."
        )

    if model_type == "unsupervised":
        if UNSUPERVISED_MODEL_PATH.exists():
            return load(UNSUPERVISED_MODEL_PATH)
        raise FileNotFoundError(
            f"Missing unsupervised model file: {UNSUPERVISED_MODEL_PATH}. Run training first."
        )

    raise ValueError(f"Unknown model type: {model_type}")


def _build_feature_row(payload: dict[str, Any]) -> pd.DataFrame:
    if not isinstance(payload, dict) or len(payload) == 0:
        raise HTTPException(status_code=400, detail="Payload must be a non-empty JSON object.")

    payload = payload.copy()
    payload.pop("satisfaction", None)

    feature_cols = _load_feature_columns()
    row = pd.DataFrame([payload])
    for c in feature_cols:
        if c not in row.columns:
            row[c] = pd.NA
    row = row[feature_cols]
    return row


def _format_prediction(model: Any, row: pd.DataFrame) -> dict[str, Any]:
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(row)[:, 1][0])
        pred = int(proba >= 0.5)
        label = "satisfied" if pred == 1 else "neutral or dissatisfied"
        return {
            "prediction": label,
            "prediction_bin": pred,
            "prob_satisfied": proba,
        }

    cluster = int(model.predict(row)[0])
    return {
        "cluster": cluster,
        "cluster_label": f"segment_{cluster}",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict/supervised")
def predict_supervised(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        model = _load_model("supervised")
        row = _build_feature_row(payload)
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return _format_prediction(model, row)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference failed: {e}")


@app.post("/predict/unsupervised")
def predict_unsupervised(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        model = _load_model("unsupervised")
        row = _build_feature_row(payload)
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        prediction = _format_prediction(model, row)
        prediction["model"] = "unsupervised"
        return prediction
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference failed: {e}")


@app.post("/predict")
def predict_alias(payload: dict[str, Any]) -> dict[str, Any]:
    return predict_supervised(payload)

