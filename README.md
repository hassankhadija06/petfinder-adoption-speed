# PetFinder Adoption Speed

A website that estimates how long a dog or cat may take to be adopted, based on its details, description and photo.

## What it does

- Enter one or several pets and get an estimate for each.
- Each pet is placed in one of five groups: same day, within a week, within a month, within three months, or no adoption after 100 days.
- Warns you if the photo doesn't seem to show a dog or cat, or shows the wrong one.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/how-it-works-dark.png">
  <img alt="Pet details, the description and the first photo go into two models, LightGBM and CatBoost. Their average score gives one of five adoption speed groups." src="images/how-it-works-light.png" width="720">
</picture>

1. **Pet details:** age, breed, color, fee, health, location and more.
2. **Description:** the words and writing style are turned into numbers (TF-IDF).
3. **Photo:** EfficientNet and MobileNet turn the first photo into numbers.
4. LightGBM and CatBoost use all of these, and their average score decides the group.

## The data

The model learned from 14,993 past listings on PetFinder.my. Same-day adoptions are rare, so they are the hardest to predict.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/adoption-speeds-dark.png">
  <img alt="Share of listings by adoption speed: same day 3%, 1 to 7 days 21%, 8 to 30 days 27%, 31 to 90 days 22%, over 100 days 28%." src="images/adoption-speeds-light.png" width="720">
</picture>

## Results

Measured with cross-validation, keeping each rescuer's pets together:

| Measure | Result |
|---|---|
| Quadratic weighted kappa | 0.443 to 0.445 |
| Exact group | about 38% of pets |
| Exact or one group away | about 78% of pets |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/predicted-and-real-dark.png">
  <img alt="Table of predicted against real adoption speed. The model is best at pets that wait over 100 days, getting 56% of them right. Most mistakes are one group away." src="images/predicted-and-real-light.png" width="720">
</picture>

The stronger the blue, the bigger the share. Correct answers are on the diagonal from top left to bottom right. The model is best at spotting pets that wait over 100 days.

### What the model relies on

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/what-it-uses-dark.png">
  <img alt="Share of LightGBM's improvement: what the photo looks like 38%, pet's details 28%, description 26%, rescuer's set of pets 8%." src="images/what-it-uses-light.png" width="720">
</picture>

This shows what the model uses, not what causes a fast adoption.

## Run it

You need Python 3.12. In the project folder, run:

```
python -m pip install -r requirements.txt
python src/server.py
```

Then open http://localhost:5000. You need internet the first time you use a photo, because one photo model downloads itself.

## Files

| File or folder | What it is |
|---|---|
| `src/server.py` | Runs the website |
| `src/model.py` | Prepares the details and predicts the speed |
| `src/photo_model.py` | Turns photos into numbers |
| `src/train.py` | Retrains the model |
| `web/index.html` | The page |
| `models/` | The trained models |
| `data/` | Breed, color and state names |
| `outputs/test_features.csv` | Column names the website needs |
| `images/` | The pictures in this README |
| `adoption_model_explained.ipynb` | Explains the model step by step |

The training data and photos are not included, so `train.py` won't run without them.

## Good to know

- Results are estimates based on past pet listings from PetFinder.my in Malaysia. Actual adoption times can vary.
- Only the first photo of each pet is analysed.

## Coming next

A photo popularity score, used as an extra input to the adoption estimate.
