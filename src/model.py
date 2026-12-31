"""The adoption speed model: turns pets' details into features and predicts the speed.

Used by server.py and train.py, so the website and the training build features the same way.
A trained model is five "parts" (one per fold), each a dictionary of everything it learned."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_FOLDER = ROOT / "models" / "website_2"
DROP = ["PetID", "RescuerID", "Description", "AdoptionSpeed", "fold"]
CATS = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "State"]
# Names that mean "no name"
NO_NAME = r"^(no\s*name.*|not? named?.*|none|unnamed|nameless|n/?a|unknown|-+|\?+)?$"

# ---------- 1. The rescuer's pets, and the listing's text ----------

def rescuer_features(table, breed_counts):
    """Describe each rescuer's set of pets, plus a few extras per listing.

    table must hold all the known pets of each RescuerID, because the averages are
    taken over the rows given. No adoption speeds are used."""
    df = table.reset_index(drop=True).copy()
    text = df["Description"] = df["Description"].fillna("")
    df["text_length"] = text.str.len()
    group = df.groupby("RescuerID")
    out = pd.DataFrame(index=df.index)
    for c in ["Age", "Fee", "text_length", "PhotoAmt", "Quantity"]:
        out[f"r_{c}_mean"] = group[c].transform("mean")
        out[f"r_{c}_std"] = group[c].transform("std")    # empty for a single pet
    out["r_type_mean"] = group["Type"].transform("mean")
    out["r_breeds"] = group["Breed1"].transform("nunique")
    out["r_states"] = group["State"].transform("nunique")
    out["age_vs_rescuer"] = df["Age"] - out["r_Age_mean"]
    same_text = df.groupby("Description")["Type"].transform("size")
    out["same_description"] = same_text.where(text != "", 1)
    out["fee_per_pet"] = df["Fee"] / df["Quantity"]
    out["breed_count"] = df["Breed1"].map(breed_counts).fillna(0)
    out["exclamations"] = text.str.count("!")
    out["capitals"] = text.str.count(r"[A-Z]") / (text.str.len() + 1)
    out["digits"] = text.str.count(r"\d")
    out["chinese"] = text.str.contains(r"[\u4e00-\u9fff]").astype(int)
    out["phone"] = text.str.contains(r"\d{7,}").astype(int)
    return out.astype(float)

def add_counts(features, known, table):
    """Tell the model how many pets it can see, and what share of the listings that is."""
    features = features.copy()
    features["pets_known"] = np.asarray(known, dtype=float)
    features["share_known"] = features["pets_known"] / table["rescuer_listings"].to_numpy()
    return features

# ---------- 2. Short summaries of the text and photo, and the helper models' guesses ----------

def reduce_text_and_photo(part, table, images, words):
    """Table columns + short text and image summaries."""
    base = table.drop(columns=DROP, errors="ignore").reset_index(drop=True)
    text = pd.DataFrame(part["text_svd"].transform(words)).add_prefix("txt_")
    small = pd.DataFrame(part["image_svd"].transform(images.fillna(0))).add_prefix("img_")
    small[images.iloc[:, 0].isna().to_numpy()] = np.nan
    x = pd.concat([base, text, small], axis=1)
    for c in CATS:
        x[c] = x[c].astype(pd.CategoricalDtype(part["levels"][c]))
    return x

def helper_inputs(part, table, images):
    """The three inputs of the ridge sub-models."""
    text = table["Description"].fillna("")
    photos = part["image_scaler"].transform(images.fillna(part["image_median"]))
    return {"word": part["word_tfidf"].transform(text),
            "char": part["char_tfidf"].transform(text), "image": photos}

def make_features(table, images, part):
    """table: rows shaped like *_features.csv, with RescuerID; images: raw image numbers."""
    words = part["tfidf"].transform(table["Description"].fillna(""))
    inputs = helper_inputs(part, table, images)
    stack = {f"sub_{n}": m.predict(inputs[n]) for n, m in part["ridge"].items()}
    return pd.concat([reduce_text_and_photo(part, table, images, words),
                      rescuer_features(table, part["breed_counts"]),
                      pd.DataFrame(stack)], axis=1)

# ---------- 3. 75 more features ----------

COUNTS = [["Breed1", "Breed2"], ["Type", "Color1", "Color2", "Color3"], ["State"],
          ["Breed1", "age_group"], ["Type", "MaturitySize", "FurLength"], ["Color1"],
          ["State", "Type"]]
AMOUNTS = ["Age", "Fee", "desc_chars", "PhotoAmt"]
BREED_WORDS = ["domestic", "short hair", "medium hair", "long hair", "mixed", "terrier",
               "retriever", "shih|poodle|malt|pomer|chihua",
               "persian|siamese|maine|british|ragdoll|bengal"]
TOPICS = {
    "urgent": "urgent|asap|soon|put to sleep|pound", "rescue": "rescue|found|stray|abandon|dumped",
    "toilet": "toilet|litter|potty|trained", "kids": "child|kids|famil",
    "playful": "playful|active|friendly|cute|adorable|manja",
    "contact": "contact|call|sms|whatsapp|email", "neuter": "neuter|spay|sterili",
    "vacc": "vaccin|deworm", "fee": r"fee|rm ?\d|free",
    "owner": "owner|moving|allerg|cannot keep|can't keep", "indoor": "indoor|cage|apartment|condo",
    "mother": "mother|mum|mommy|siblings|litter of", "sick": "sick|injur|vet|skin|wound",
    "malay": r"\b(?:dan|yang|untuk|kucing|anak|saya|boleh|sangat)\b",
    "cond": "must|only|serious|condition|interview"}

def extra_features(table, ref, new):
    """75 features. table needs Name. new: True for pets that are not in the training data."""
    d, new = table.reset_index(drop=True), int(new)
    out = pd.DataFrame(index=d.index)
    keys = lambda names: (d[names[0]] if len(names) == 1 else
                          pd.Series(list(zip(*(d[n] for n in names))), index=d.index))
    # How common: listings that share these details, counting the pet itself
    for names, counts in zip(COUNTS, ref["counts"]):
        out["n_" + "_".join(names)] = [counts.get(key, 0) + new for key in keys(names)]
    # Compared with similar pets
    for k in ["Breed1", "State"]:
        for c in AMOUNTS:
            usual = [ref["means"][k, c].get(key, ref["type_means"][c][key[0]])
                     for key in zip(d["Type"], d[k])]
            out[f"{c}_mean_{k}"] = usual
            out[f"{c}_vs_{k}"] = d[c] - out[f"{c}_mean_{k}"]
    for c in AMOUNTS:   # 0 = lowest among pets of this type and age group, 1 = highest
        place = []
        for value, kind, age in zip(d[c], d["Type"], d["age_group"]):
            others = ref["ranges"][c, kind, age]
            low, high = np.searchsorted(others, value), np.searchsorted(others, value, "right")
            place.append((low + high + 1 + new) / 2 / (len(others) + new))
        out[f"{c}_pct_group"] = place
    # Combinations
    care = d[["Vaccinated", "Dewormed", "Sterilized"]]
    out["care_yes"], out["care_unsure"] = (care == 1).sum(axis=1), (care == 3).sum(axis=1)
    out["care_per_age"] = out["care_yes"] / (d["Age"] + 1)
    out["age_years"] = d["Age"] // 12
    out["age_whole_year"] = (d["Age"] % 12 == 0) & (d["Age"] > 0)
    out["fee_x_age"] = d["Fee"] / (d["Age"] + 1)
    out["type_age"] = d["Type"] * 1000 + d["Age"].clip(upper=60)
    out["photos_per_pet"] = d["PhotoAmt"] / d["Quantity"]
    out["fee_per_photo"] = d["Fee"] / (d["PhotoAmt"] + 1)
    out["young_small"] = (d["Age"] <= 3) & (d["MaturitySize"] == 1)
    out["puppy_pure"] = (d["Age"] <= 6) & (d["mixed_breed"] == 0)
    out["size_fur"] = d["MaturitySize"] * 10 + d["FurLength"]
    out["any_media"] = d["PhotoAmt"] + d["VideoAmt"]
    # Words in the breed's name
    breed = pd.Series([ref["breed_names"].get(b, "") for b in d["Breed1"]], index=d.index, dtype=object)
    for words in BREED_WORDS:
        out["br_" + words[:9]] = breed.str.contains(words)
    # Writing style
    text = d["Description"].fillna("").astype(object)
    small, words = text.str.lower(), text.str.lower().str.split()
    n = words.str.len().clip(lower=1)
    out["word_len"] = text.str.len() / n
    out["unique_share"] = words.map(lambda w: len(set(w))) / n
    out["sentences"] = text.str.count(r"[.!?]+") + 1
    out["words_per_sentence"] = n / out["sentences"]
    out["commas"], out["questions"] = text.str.count(","), text.str.count(r"\?")
    out["caps_words"] = text.str.count(r"\b[A-Z]{3,}\b")
    for topic, pattern in TOPICS.items():
        out["t_" + topic] = small.str.count(pattern)
    name = d["Name"].fillna("").astype(object).str.lower().str.strip()
    out["name_in_text"] = [len(a) > 2 and a in b for a, b in zip(name, small)]
    out["name_len"], out["name_words"] = name.str.len(), name.str.split().str.len()
    out["name_digit"] = name.str.contains(r"\d")
    return out.astype(float)

# ---------- 4. The second photo model's numbers ----------

def photo_table(part, x, missing, guess):
    out = pd.DataFrame(part["pca"].transform(x)).add_prefix("photo2_")
    out[missing] = np.nan
    out["sub_photo2"] = guess
    return out

def photos_2(numbers, part):
    numbers = numbers.astype("float32")
    x = part["scaler"].transform(np.where(np.isnan(numbers), part["median"], numbers))
    return photo_table(part, x, np.isnan(numbers[:, 0]), part["ridge"].predict(x))

# ---------- 5. Predicting ----------

def as_text(x):
    x = x.copy()
    for c in CATS:   # a value never seen in training is missing here
        x[c] = [str(v) if pd.notna(v) else "nan" for v in x[c].astype(object)]
    return x

def predict_score(x, part):
    return (part["lightgbm"].predict(x) + part["catboost"].predict(as_text(x))) / 2

def website_features(table, images, images_2, part):
    """table: every pet entered together, with Name and RescuerID; images: numbers from the
    first photo model; images_2: numbers from the second."""
    details = table.drop(columns="Name")
    known = details.groupby("RescuerID")["Type"].transform("size")
    return pd.concat([add_counts(make_features(details, images, part), known, details),
                      extra_features(table, part["reference"], new=True),
                      photos_2(images_2, part["photos_2"])], axis=1)

def website_scores(table, images, images_2, models):
    """One score per pet: the average over the five fold models."""
    return np.mean([predict_score(website_features(table, images, images_2, m), m)
                    for m in models], axis=0)

def to_class(scores, cuts):
    """Turn scores into the five speed groups, 0 (fastest) to 4 (slowest)."""
    return np.digitize(scores, np.sort(cuts))

def load_model(folder=MODEL_FOLDER):
    """The five fold models and the cut-offs between the speed groups."""
    folder = Path(folder)
    return {"models": [joblib.load(folder / f"fold{k}.joblib") for k in range(5)],
            "cuts": joblib.load(folder / "cuts.joblib")}
