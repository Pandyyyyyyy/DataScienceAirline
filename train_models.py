from __future__ import annotations

from pathlib import Path
import shutil

from joblib import dump

from src.modeling import train_all


if __name__ == "__main__":
    out = train_all(train_path="train.csv", artifacts_dir="artifacts")
    print("Saved supervised model to:", out.supervised_path)
    print("Saved unsupervised model to:", out.unsupervised_path)
    print("Saved metrics to:", out.metrics_path)

    # Livrable attendu: model.pkl à la racine
    # On évite de dupliquer un gros fichier en copiant: on déplace le modèle supervisé vers model.pkl.
    root_model = Path("model.pkl")
    if root_model.exists():
        root_model.unlink()

    shutil.copy2(out.supervised_path, root_model)
    print("Saved root model to: model.pkl (copied from artifacts)")

