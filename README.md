# AI-Powered Smart Crop Recommendation System

A beginner-friendly precision-farming project that trains machine-learning classifiers to recommend a crop from soil nutrient and weather parameters.

## Features

- Loads the included crop dataset or accepts another compatible CSV.
- Cleans the data and uses a stratified 80:20 train/test split.
- Trains and compares Decision Tree and Random Forest classifiers.
- Reports accuracy, weighted precision, weighted recall and weighted F1-score.
- Selects the model with the highest weighted F1-score on a held-out test set.
- Accepts nitrogen (N), phosphorus (P), potassium (K), temperature, humidity, soil pH and rainfall values.
- Displays predicted crop and top three class probability scores.
- Visualizes crop distribution, a confusion matrix and feature importance.
- Allows users to download model metrics and a cleaned dataset.

## Repository structure

```text
ML-Based-Smart-Crop-Recommendation-System/
├── app.py
├── Crop_recommendation.csv
├── requirements.txt
├── Smart_Crop_Dashboard_Colab.ipynb
├── README.md
└── .gitignore
```

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501). The app loads `Crop_recommendation.csv` from the same folder by default. A compatible CSV can also be uploaded in the sidebar.

## Run in Google Colab

1. Open `Smart_Crop_Dashboard_Colab.ipynb` in Google Colab.
2. Run notebook cells in order.
3. Upload the dataset when prompted if the notebook requests it.
4. When prompted, upload `Crop_recommendation.csv`.
5. Open the Streamlit dashboard embedded in the notebook.

## Dataset format

The CSV must contain these columns:

```text
N, P, K, temperature, humidity, ph, rainfall, label
```

The included dataset contains labeled examples. Keep the dataset's original attribution and license when redistributing it; verify the source and license terms before publishing a public copy.

## Methodology

1. Convert the seven input columns to numeric values.
2. Remove rows with missing required values and duplicate rows.
3. Split the dataset using `test_size=0.20`, `random_state=42`, and `stratify=y`.
4. Train a Decision Tree and a Random Forest with 200 trees.
5. Compare models using accuracy, weighted precision, weighted recall and weighted F1-score.
6. Use the model with the highest weighted F1-score for interactive predictions.

## Important limitations

- This is an educational, dataset-based prototype; it does not collect live sensor readings or measure actual field conditions.
- Test metrics describe performance on a held-out portion of this dataset. They do not establish performance on new farms, regions or seasons.
- Displayed class probabilities are model scores, not guaranteed crop success rates and not necessarily calibrated confidence values.
- Recommendations should be checked against local soil tests, weather forecasts and qualified agricultural guidance before real farming decisions.

## Technologies

Python, Streamlit, Pandas, NumPy, Matplotlib and scikit-learn.
