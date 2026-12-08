# AI-Powered Smart Crop Recommendation System

A beginner-friendly precision-farming project that recommends a crop from seven soil and weather parameters using supervised machine learning.

## Features

- Interactive Streamlit dashboard.
- Decision Tree and Random Forest model training and comparison.
- Stratified 80:20 train/test split.
- Accuracy, weighted precision, weighted recall, and weighted F1-score.
- Top-three crop predictions with model probability scores.
- Crop distribution visualization and confusion matrix.
- Feature-importance visualization.
- Dataset preview, summary statistics, and CSV downloads.

## Repository structure

```text
ML-Based-Smart-Crop-Recommendation-System/
├── app.py
├── requirements.txt
├── Smart_Crop_Dashboard_Colab.ipynb
├── README.md
└── .gitignore
```

## Dataset

The dataset is not included in this repository. Use the `Crop_recommendation.csv` file supplied with the project or another compatible dataset that you are permitted to use.

The CSV must contain these columns:

```text
N, P, K, temperature, humidity, ph, rainfall, label
```

The app can load `Crop_recommendation.csv` from the same folder as `app.py`, or you can upload a compatible CSV from the dashboard sidebar. The Google Colab notebook prompts you to upload the CSV.

## Run locally

Python 3.10 or newer is recommended.

1. Download or clone this repository.
2. Place `Crop_recommendation.csv` beside `app.py`.
3. Create and activate a virtual environment.
4. Install dependencies and start Streamlit:

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit, usually `http://localhost:8501`.

## Run in Google Colab

1. Open `Smart_Crop_Dashboard_Colab.ipynb` in Google Colab.
2. Run the notebook cells in order.
3. When prompted, upload `Crop_recommendation.csv`.
4. View and use the dashboard embedded in the notebook.

## Methodology

1. Convert the seven input columns to numeric values.
2. Remove rows with missing required values and duplicate rows.
3. Split the data using `test_size=0.20`, `random_state=42`, and `stratify=y`.
4. Train a Decision Tree and a Random Forest with 200 trees.
5. Compare both models using accuracy, weighted precision, weighted recall, and weighted F1-score.
6. Select the model with the highest weighted F1-score for interactive predictions.

## Limitations

- This is an educational, dataset-based prototype. It does not collect live sensor readings or verify actual field conditions.
- Test metrics describe performance on a held-out portion of the supplied dataset; they do not establish performance on new farms, regions, or seasons.
- Model probability scores are not guaranteed crop success rates and may not be calibrated.
- Validate real farming decisions using local soil tests, current weather data, and qualified agricultural guidance.

## Technologies

Python, Streamlit, Pandas, NumPy, Matplotlib, and scikit-learn.
