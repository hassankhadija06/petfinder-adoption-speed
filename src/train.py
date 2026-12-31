"""Trains the adoption speed model again.  Run:  python src/train.py

The website doesn't need this file. Use it when the data or the features change.
It goes through these steps and skips the ones whose result is already saved, so to redo a
step, delete its file first:
  1. outputs/folds.csv                 which pets are used to test which model
  2. outputs/train_features.csv and test_features.csv   tidy tables with simple features
  3. outputs/image_features.csv        first photo model's numbers (slow)
  4. outputs/image_features_2.joblib   second photo model's numbers (slow)
  5. models/dog_or_cat.joblib          only for the photo warning on the page
  6. models/website_2/                 the model itself, always trained again
Before step 6 saves, the model you had is copied to models/website_2_before_<date and time>."""
import shutil
from datetime import datetime

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import (AMOUNTS, CATS, COUNTS, MODEL_FOLDER, NO_NAME, ROOT, add_counts, as_text,
                   extra_features, helper_inputs, make_features, photo_table, photos_2,
                   predict_score, reduce_text_and_photo, rescuer_features, to_class)

DATA, OUT = ROOT / "data", ROOT / "outputs"
TEXT_COLUMNS, IMAGE_COLUMNS = 30, 20
RIDGE = {"word": 8, "char": 8, "image": 3000}
ROUNDS = 1200
LGB_PARAMS = dict(objective="regression", learning_rate=0.01, num_leaves=31,
                  min_data_in_leaf=50, feature_fraction=0.7, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=1.0, cat_smooth=20, seed=42, verbosity=-1)

# ---------- Scoring ----------

def qwk(y, p):
    return cohen_kappa_score(y, p, labels=[0, 1, 2, 3, 4], weights="quadratic")

def fit_cuts(y, scores):
    start = np.quantile(scores, np.cumsum(np.bincount(y) / len(y))[:-1])
    return minimize(lambda c: -qwk(y, to_class(scores, c)), start, method="Nelder-Mead",
                    options={"maxiter": 2000}).x

# ---------- Steps 1 to 5: preparing the data ----------

def make_folds():
    """Five groups of pets. All pets of one rescuer stay in the same group."""
    train = pd.read_csv(DATA / "train" / "train.csv")
    y = train["AdoptionSpeed"]
    train["fold"] = -1
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (_, valid_idx) in enumerate(splitter.split(train, y, groups=train["RescuerID"])):
        train.loc[valid_idx, "fold"] = fold
    assert (train["fold"] >= 0).all()
    assert train.groupby("RescuerID")["fold"].nunique().max() == 1
    train[["PetID", "fold"]].to_csv(OUT / "folds.csv", index=False)

def add_features(df):
    """Clean a table and add simple features."""
    df = df.copy()
    name = df["Name"].fillna("").str.strip()
    df["has_name"] = (~name.str.lower().str.match(NO_NAME)).astype(int)

    df["Description"] = df["Description"].fillna("").str.strip()
    df["desc_chars"] = df["Description"].str.len()
    df["desc_words"] = df["Description"].str.split().str.len()

    # If Breed1 is empty, the breed is taken from Breed2
    move = (df["Breed1"] == 0) & (df["Breed2"] != 0)
    df.loc[move, "Breed1"] = df.loc[move, "Breed2"]
    df.loc[move, "Breed2"] = 0
    df["mixed_breed"] = ((df["Breed1"] == 307) |
                         ((df["Breed2"] != 0) & (df["Breed2"] != df["Breed1"]))).astype(int)

    df["color_count"] = (df[["Color1", "Color2", "Color3"]] != 0).sum(axis=1)
    df["has_photo"] = (df["PhotoAmt"] > 0).astype(int)
    df["is_free"] = (df["Fee"] == 0).astype(int)
    df["age_group"] = pd.cut(df["Age"], [-1, 2, 4, 12, 36, 10_000], labels=False)
    df["rescuer_listings"] = df.groupby("RescuerID")["PetID"].transform("size")
    return df.drop(columns="Name")

def make_tables():
    for part in ["train", "test"]:
        raw = pd.read_csv(DATA / part / f"{part}.csv")
        add_features(raw).to_csv(OUT / f"{part}_features.csv", index=False)

def make_photo_numbers_1():
    """The first photo of every pet, described by the first photo model."""
    import torch
    from PIL import Image
    from photo_model import load_photo_model_1
    pets, paths = [], []
    for part in ["train", "test"]:
        table = pd.read_csv(DATA / part / f"{part}.csv", usecols=["PetID", "PhotoAmt"])
        found = list(table.loc[table["PhotoAmt"] > 0, "PetID"])
        pets += found
        paths += [DATA / f"{part}_images" / f"{pet}-1.jpg" for pet in found]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, prepare, _ = load_photo_model_1()
    model, rows = model.to(device), []
    with torch.no_grad():
        for i in range(0, len(paths), 64):
            batch = [prepare(Image.open(p).convert("RGB")) for p in paths[i:i + 64]]
            rows.append(model(torch.stack(batch).to(device)).cpu())
            print(min(i + 64, len(paths)), "of", len(paths), flush=True)
    out = pd.DataFrame(torch.cat(rows).numpy()).add_prefix("img_")
    out.insert(0, "PetID", pets)
    out.to_csv(OUT / "image_features.csv", index=False, float_format="%.5f")

def make_photo_numbers_2():
    """The first photo of every training pet, described by the second photo model."""
    from photo_model import load_photo_model_2, photo_numbers_2
    pets = pd.read_csv(OUT / "train_features.csv", usecols=["PetID", "PhotoAmt"])
    pets = list(pets.loc[pets["PhotoAmt"] > 0, "PetID"])
    folder, model, rows = DATA / "train_images", load_photo_model_2(), []
    for i in range(0, len(pets), 64):
        rows.append(photo_numbers_2(model, [folder / f"{pet}-1.jpg" for pet in pets[i:i + 64]]))
        print(min(i + 64, len(pets)), "of", len(pets), flush=True)
    joblib.dump({"PetID": pets, "numbers": np.concatenate(rows)}, OUT / "image_features_2.joblib")

def train_dog_or_cat():
    """Tells dog photos from cat photos, for the warning on the page only."""
    pets = pd.read_csv(OUT / "train_features.csv", usecols=["PetID", "RescuerID", "Type"])
    table = pets.merge(pd.read_csv(OUT / "image_features.csv"), on="PetID")
    x = table.drop(columns=["PetID", "RescuerID", "Type"]).to_numpy("float32")
    cat = (table["Type"] == 2).to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=200))

    # Each photo is judged by a model that never saw that rescuer's pets
    chance = cross_val_predict(model, x, cat, groups=table["RescuerID"], cv=GroupKFold(5),
                               method="predict_proba")[:, 1]
    print(f"Dog or cat, correct: {np.mean((chance > 0.5) == cat):.1%} of {len(cat)} photos")
    wrong = np.where(cat, chance < 0.05, chance > 0.95)
    print(f"Would wrongly warn about the type: {wrong.mean():.2%}")

    model.fit(x, cat)
    scale, line = model[0], model[1]
    weights = line.coef_[0] / scale.scale_
    joblib.dump({"weights": weights, "bias": line.intercept_[0] - weights @ scale.mean_},
                ROOT / "models" / "dog_or_cat.joblib")

# ---------- Learning the features from the training pets ----------

def known_pets(table, sizes, breed_counts, seed):
    """Rescuer features for every pet when only sizes[i] of its rescuer's pets are known.

    The pet itself is always one of them; the others are picked at random."""
    table = table.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    groups = table.groupby("RescuerID").indices
    rows, start = [], []
    for i, (rescuer, size) in enumerate(zip(table["RescuerID"], sizes)):
        others = groups[rescuer][groups[rescuer] != i]
        start.append(len(rows))
        rows += [i, *rng.choice(others, min(int(size) - 1, len(others)), replace=False)]
    count = np.diff(start + [len(rows)])
    small = table.iloc[rows].copy()
    small["RescuerID"] = np.repeat(np.arange(len(table)), count)
    out = rescuer_features(small, breed_counts).iloc[start].reset_index(drop=True)
    return add_counts(out, count, table)

def fit_features(table, images, y, levels, breed_counts):
    """Learn everything from the training pets. Returns the fitted parts and features."""
    text = table["Description"].fillna("")
    part = {"levels": levels, "breed_counts": breed_counts}
    part["tfidf"] = TfidfVectorizer(min_df=3, ngram_range=(1, 2), sublinear_tf=True,
                                    strip_accents="unicode")
    words = part["tfidf"].fit_transform(text)
    part["text_svd"] = TruncatedSVD(n_components=100, random_state=42).fit(words)
    part["image_svd"] = TruncatedSVD(n_components=64, random_state=42).fit(images.dropna())
    # Only the first, strongest directions are kept: more of them hurt the score
    part["text_svd"].components_ = part["text_svd"].components_[:TEXT_COLUMNS]
    part["image_svd"].components_ = part["image_svd"].components_[:IMAGE_COLUMNS]

    part["word_tfidf"] = TfidfVectorizer(min_df=3, ngram_range=(1, 2), sublinear_tf=True,
                                         strip_accents="unicode", max_features=60000).fit(text)
    part["char_tfidf"] = TfidfVectorizer(min_df=5, analyzer="char_wb", ngram_range=(3, 5),
                                         sublinear_tf=True, max_features=60000).fit(text)
    part["image_median"] = images.median().to_dict()
    part["image_scaler"] = StandardScaler().fit(images.fillna(part["image_median"]))

    # Training pets get sub-model predictions from models that never saw their rescuer
    inputs, stack = helper_inputs(part, table, images), {}
    groups = table["RescuerID"].to_numpy()
    part["ridge"] = {}
    for name, alpha in RIDGE.items():
        x, held_out = inputs[name], np.zeros(len(y))
        for a, b in GroupKFold(4).split(y, y, groups):
            held_out[b] = Ridge(alpha=alpha).fit(x[a], y[a]).predict(x[b])
        stack[f"sub_{name}"] = held_out
        part["ridge"][name] = Ridge(alpha=alpha).fit(x, y)
    x = pd.concat([reduce_text_and_photo(part, table, images, words),
                   rescuer_features(table, breed_counts), pd.DataFrame(stack)], axis=1)
    return part, x

def learn_reference(table, breed_names):
    """What is normal among the training pets: counts, averages and typical ranges."""
    return {"breed_names": {int(k): str(v).lower() for k, v in breed_names.items()},
            "counts": [table.groupby(keys).size().to_dict() for keys in COUNTS],
            "means": {(k, c): table.groupby(["Type", k])[c].mean().to_dict()
                      for k in ["Breed1", "State"] for c in AMOUNTS},
            "type_means": {c: table.groupby("Type")[c].mean().to_dict() for c in AMOUNTS},
            "ranges": {(c, *group): np.sort(rows[c].to_numpy(float)) for c in AMOUNTS
                       for group, rows in table.groupby(["Type", "age_group"])}}

def fit_photos_2(numbers, y, rescuers):
    """Learn to summarise the second photo model's numbers. Returns the parts and features."""
    numbers = numbers.astype("float32")
    part = {"median": np.nanmedian(numbers, axis=0)}
    missing = np.isnan(numbers[:, 0])
    filled = np.where(np.isnan(numbers), part["median"], numbers)
    part["scaler"] = StandardScaler().fit(filled)
    x = part["scaler"].transform(filled)
    part["pca"] = PCA(30, svd_solver="randomized", random_state=0).fit(x[~missing])
    held_out = np.zeros(len(y))   # guesses from models that never saw the pet's rescuer
    for a, b in GroupKFold(4).split(x, y, rescuers):
        held_out[b] = Ridge(alpha=3000).fit(x[a], y[a]).predict(x[b])
    part["ridge"] = Ridge(alpha=3000).fit(x, y)
    return part, photo_table(part, x, missing, held_out)

# ---------- Step 6: training the model ----------

def train_model():
    """Each pet is shown with one, a few or all of its rescuer's pets, as on the website."""
    train = pd.read_csv(OUT / "train_features.csv").merge(
        pd.read_csv(OUT / "folds.csv"), on="PetID", validate="one_to_one")
    test = pd.read_csv(OUT / "test_features.csv")
    images = pd.read_csv(OUT / "image_features.csv").set_index("PetID")
    names = pd.read_csv(DATA / "train" / "train.csv", usecols=["PetID", "Name"])
    train["Name"] = train["PetID"].map(names.set_index("PetID")["Name"])
    breed_names = pd.read_csv(DATA / "breed_labels.csv")
    breed_names = breed_names.set_index("BreedID")["BreedName"].to_dict()
    saved = joblib.load(OUT / "image_features_2.joblib")
    images_2 = pd.DataFrame(saved["numbers"], index=saved["PetID"])
    images_2 = images_2.reindex(train["PetID"]).to_numpy()

    y, fold = train["AdoptionSpeed"].to_numpy(), train["fold"].to_numpy()
    levels = {c: [int(v) for v in sorted(set(train[c]) | set(test[c]))] for c in CATS}
    breed_counts = train["Breed1"].value_counts().to_dict()
    reference = learn_reference(train, breed_names)      # no adoption speeds are used here
    extra = extra_features(train, reference, new=False)

    rng, n = np.random.default_rng(5), len(train)
    total = train.groupby("RescuerID")["Type"].transform("size").to_numpy()
    # What the model practises on: one pet, 2 to 5 pets, or all of them
    practice = np.choose(rng.integers(0, 3, n), [np.ones(n, int), rng.integers(2, 6, n), total])
    practice = known_pets(train, practice, breed_counts, seed=1)
    # What it is tested on
    tests = {"one pet": known_pets(train, np.ones(n, int), breed_counts, seed=2),
             "a few pets": known_pets(train, rng.integers(2, 4, n), breed_counts, seed=3),
             "all pets": known_pets(train, total, breed_counts, seed=4)}
    group = list(practice.columns)
    oof, models = {name: np.zeros(n) for name in tests}, []
    train = train.drop(columns="Name")

    for k in range(5):
        tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        table, target = train.iloc[tr], y[tr]
        part, x = fit_features(table, images.reindex(table["PetID"]), target, levels, breed_counts)
        x[group] = practice.iloc[tr].to_numpy()
        part["reference"] = reference
        part["photos_2"], photo = fit_photos_2(images_2[tr], target, table["RescuerID"].to_numpy())
        x = pd.concat([x, extra.iloc[tr].reset_index(drop=True), photo], axis=1)
        part["lightgbm"] = lgb.train(dict(LGB_PARAMS, feature_fraction=0.3),
                                     lgb.Dataset(x, target), num_boost_round=ROUNDS)
        part["catboost"] = CatBoostRegressor(
            iterations=2000, learning_rate=0.02, depth=6, cat_features=CATS, random_seed=42,
            verbose=False, allow_writing_files=False).fit(as_text(x), target)
        held_out = train.iloc[va]
        x_va = make_features(held_out, images.reindex(held_out["PetID"]), part)
        more = [extra.iloc[va].reset_index(drop=True), photos_2(images_2[va], part["photos_2"])]
        for name, view in tests.items():
            x_va[group] = view.iloc[va].to_numpy()
            oof[name][va] = predict_score(pd.concat([x_va, *more], axis=1), part)
        models.append(part)
        print("finished fold", k, flush=True)

    # One set of cut-offs for all three cases; each fold is judged with the others' cut-offs
    def cuts_from(rows):
        return fit_cuts(np.tile(y[rows], len(oof)), np.concatenate([s[rows] for s in oof.values()]))

    for name, scores in oof.items():
        pred = np.zeros(n, int)
        for k in range(5):
            pred[fold == k] = to_class(scores[fold == k], cuts_from(fold != k))
        print(f"{name}: CV QWK {qwk(y, pred):.4f}")

    if (MODEL_FOLDER / "cuts.joblib").exists():   # keep the model we had
        backup = MODEL_FOLDER.with_name(f"website_2_before_{datetime.now():%Y-%m-%d_%H%M%S}")
        shutil.copytree(MODEL_FOLDER, backup)
        print("Your earlier model was copied to", backup.relative_to(ROOT))
    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)
    for k, part in enumerate(models):
        joblib.dump(part, MODEL_FOLDER / f"fold{k}.joblib", compress=3)
    joblib.dump(cuts_from(np.full(n, True)), MODEL_FOLDER / "cuts.joblib")
    print("Saved models/website_2")

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    steps = [(make_folds, ["outputs/folds.csv"]),
             (make_tables, ["outputs/train_features.csv", "outputs/test_features.csv"]),
             (make_photo_numbers_1, ["outputs/image_features.csv"]),
             (make_photo_numbers_2, ["outputs/image_features_2.joblib"]),
             (train_dog_or_cat, ["models/dog_or_cat.joblib"])]
    for step, files in steps:
        if all((ROOT / f).exists() for f in files):
            print("Already there:", ", ".join(files), flush=True)
        else:
            print("Making", ", ".join(files), flush=True)
            step()
    train_model()
