from fastapi import FastAPI, HTTPException
from model_pipeline import load_model, predict as predict_fn

MODEL_PATH = "model_xgb.joblib"

app = FastAPI(title="ML Predict API")

# Chargement du modèle au démarrage
try:
    model, columns = load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    model, columns = None, None
    print(f"Erreur de chargement du modèle : {e}")


@app.get("/")
def root():
    return {"message": "API de prédiction opérationnelle. Voir /docs"}


@app.post("/predict")
def predict(features: dict):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.
    Args: features (dict): dictionnaire contenant les caractéristiques.
    Returns: dict avec la prédiction du modèle.
    Raises: HTTPException si une erreur survient.
    """
    if model is None or columns is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    try:
        return predict_fn(model, columns, features)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {e}")
