"""Serves the designed page and runs the trained model.  Run:  python src/server.py"""
import json
import re
import socket
import sys
from functools import lru_cache
from pathlib import Path
from urllib.error import URLError

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from model import NO_NAME, load_model, to_class, website_scores

ROOT = Path(__file__).resolve().parent.parent
WEB, DATA = ROOT / "web", ROOT / "data"
NUMBERS = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
           "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
           "Quantity", "Fee", "State", "VideoAmt", "rescuer_listings"]

app = Flask(__name__)
bundle = load_model()
COLUMNS = list(pd.read_csv(ROOT / "outputs" / "test_features.csv", nrows=0).columns)

@lru_cache(maxsize=1)
def load_first_photo_model():
    from photo_model import load_photo_model_1   # only loaded when a photo is sent
    return load_photo_model_1()

def photo_numbers(photo):
    import torch
    model, prepare, _ = load_first_photo_model()
    with torch.no_grad():
        return model(prepare(Image.open(photo).convert("RGB")).unsqueeze(0))

def image_numbers(photo):
    names = bundle["models"][0]["image_svd"].feature_names_in_
    if photo is None:
        return pd.DataFrame(np.nan, index=[0], columns=names)
    return pd.DataFrame(photo_numbers(photo).numpy(), columns=names)

@lru_cache(maxsize=1)
def load_second_photo_model():
    from photo_model import load_photo_model_2
    return load_photo_model_2()

def image_numbers_2(photo):
    """The second photo model's description of the same photo."""
    if photo is None:
        return np.full((1, 1280), np.nan)
    from photo_model import photo_numbers_2
    photo.seek(0)   # the first photo model has already read this file
    return photo_numbers_2(load_second_photo_model(), [photo])

def photo_shows(photo):
    """What the photo seems to show: "nothing" (no dog or cat), "dog", "cat" or "unsure"."""
    import torch
    numbers = photo_numbers(photo)
    with torch.no_grad():
        evidence = load_first_photo_model()[2](numbers)[0]
    # EfficientNet knows 1,000 things: 151 to 268 are dog breeds, 281 to 285 are cats
    # The best dog or cat score counts even if an object, like the pet's basket, scores higher
    if max(evidence[151:269].max(), evidence[281:286].max()) < 4:
        return "nothing"
    # Its cat names are few and it mixes up kittens and puppies, so dog_or_cat.joblib decides
    kind = joblib.load(ROOT / "models" / "dog_or_cat.joblib")
    cat = 1 / (1 + np.exp(-(numbers.numpy()[0] @ kind["weights"] + kind["bias"])))
    return "cat" if cat > 0.95 else "dog" if cat < 0.05 else "unsure"

@app.get("/")
def home():
    return send_from_directory(WEB, "index.html")

@app.get("/hero.jpg")
def hero():
    return send_from_directory(WEB, "hero.jpg")

@app.get("/options")
def options():
    read = lambda name: pd.read_csv(DATA / name).to_dict("records")
    return jsonify(breeds=read("breed_labels.csv"), colors=read("color_labels.csv"),
                   states=read("state_labels.csv"))

def pet_row(values, photos):
    """One pet's answers, in the same shape as a row of the training table."""
    row = {key: int(values[key]) for key in NUMBERS}
    if row["Quantity"] < 1 or row["rescuer_listings"] < 1:
        raise ValueError("Quantity and total listings must be at least 1")
    name = str(values.get("name") or "").strip().lower()
    text = str(values.get("Description") or "").strip()
    row.update(
        Name=str(values.get("name") or "").strip(),
        Description=text, PhotoAmt=len(photos),
        has_name=int(not re.match(NO_NAME, name)),
        desc_chars=len(text), desc_words=len(text.split()),
        color_count=sum(row[c] != 0 for c in ["Color1", "Color2", "Color3"]),
        has_photo=int(bool(photos)), is_free=int(row["Fee"] == 0),
        age_group=int(np.searchsorted([2, 4, 12, 36], row["Age"])),
        mixed_breed=int(row["Breed1"] == 307 or
                        row["Breed2"] not in (0, row["Breed1"])))
    return row

def explain(error):
    """A message the page can show. The full error is printed in the Command Prompt window."""
    if isinstance(error, UnidentifiedImageError):
        return "This photo could not be opened. Please try a JPG or PNG."
    if isinstance(error, ImportError):
        return f"A Python package is missing: {error.name}. Install it with pip, then restart the server."
    if isinstance(error, URLError):
        return "The photo model needs an internet connection the first time it is used."
    if isinstance(error, (KeyError, TypeError)):
        return "Some of this pet's answers are missing."
    if isinstance(error, ValueError):
        return "Some of this pet's answers are missing or not valid."
    return f"Something went wrong ({type(error).__name__}). The Command Prompt window has the details."

def predict_together(pets):
    """pets: (answers, photos) for each pet of one person. Returns a result for each.

    A pet with a problem gets an error message and the others are still scored."""
    results, rows, numbers, numbers_2 = [None] * len(pets), {}, {}, {}
    for i, (values, photos) in enumerate(pets):
        try:
            row = pet_row(values, photos)
            photo = photos[0] if photos else None
            numbers[i], numbers_2[i] = image_numbers(photo), image_numbers_2(photo)
            rows[i] = row
        except Exception as error:
            app.logger.exception("Pet %d failed", i + 1)
            results[i] = {"error": explain(error)}
    if rows:
        table = pd.DataFrame(list(rows.values())).reindex(columns=[*COLUMNS, "Name"])
        table["RescuerID"] = "visitor"   # all pets sent together belong to one person
        # Someone who enters 3 pets has at least 3 listings, whatever the form says
        table["rescuer_listings"] = table["rescuer_listings"].clip(lower=len(table))
        photos = pd.concat([numbers[i] for i in rows], ignore_index=True)
        photos_2 = np.concatenate([numbers_2[i] for i in rows])
        scores = website_scores(table, photos, photos_2, bundle["models"])
        for i, speed in zip(rows, to_class(scores, bundle["cuts"])):
            results[i] = {"speed": int(speed)}
    return results

@app.post("/check_photo")
def check_photo():
    """Only for a warning on the page. It never changes or blocks a prediction."""
    try:
        return jsonify(shows=photo_shows(request.files["photo"]))
    except Exception as error:
        app.logger.exception("Photo check failed")
        return jsonify(error=explain(error)), 400

@app.post("/predict_all")
def predict_all():
    """pets: a JSON list of answers. photos_0, photos_1...: each pet's photos."""
    try:
        pets = [(values, [p for p in request.files.getlist(f"photos_{i}") if p.filename])
                for i, values in enumerate(json.loads(request.form["pets"]))]
        return jsonify(results=predict_together(pets))
    except Exception as error:
        app.logger.exception("Prediction failed")
        return jsonify(error=explain(error)), 400

@app.post("/predict")
def predict():
    """One pet on its own."""
    photos = [p for p in request.files.getlist("photos") if p.filename]
    result = predict_together([(request.form, photos)])[0]
    return jsonify(result), 400 if "error" in result else 200

if __name__ == "__main__":
    # Windows lets two servers share a port, and the older one may then answer the page
    with socket.socket() as test:
        test.settimeout(1)
        if test.connect_ex(("127.0.0.1", 5000)) == 0:
            sys.exit("Another server is already running on port 5000. "
                     "Close its Command Prompt window (or press Ctrl+C there), then try again.")
    app.run(port=5000)
