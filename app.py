from pathlib import Path
from io import BytesIO
import lzma

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

st.set_page_config(
    page_title="Smart Crop Recommendation",
    page_icon="🌱",
    layout="wide",
)


@st.cache_resource(show_spinner="Training the machine-learning models...")
def prepare_and_train(csv_bytes: bytes):
    """Load the CSV, clean it, split it, and train two classifiers."""
    df = pd.read_csv(BytesIO(csv_bytes))

    missing_columns = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_columns:
        raise ValueError(
            "The CSV is missing required columns: " + ", ".join(missing_columns)
        )

    df = df[FEATURES + [TARGET]].copy()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET] = df[TARGET].astype("string").str.strip().str.lower()
    df = df.dropna(subset=FEATURES + [TARGET])
    df = df.drop_duplicates().reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid data rows remain after cleaning the CSV.")
    if df[TARGET].nunique() < 2:
        raise ValueError("The dataset must contain at least two crop classes.")

    X = df[FEATURES]
    y = df[TARGET].astype(str)

    class_counts = y.value_counts()
    if class_counts.min() < 2:
        raise ValueError(
            "Each crop class needs at least two rows for a stratified train/test split."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),
    }

    rows = []
    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        rows.append(
            {
                "Model": name,
                "Accuracy (%)": accuracy_score(y_test, y_pred) * 100,
                "Precision (%)": precision_score(
                    y_test, y_pred, average="weighted", zero_division=0
                ) * 100,
                "Recall (%)": recall_score(
                    y_test, y_pred, average="weighted", zero_division=0
                ) * 100,
                "F1-score (%)": f1_score(
                    y_test, y_pred, average="weighted", zero_division=0
                ) * 100,
            }
        )

    results = pd.DataFrame(rows).sort_values(
        "F1-score (%)", ascending=False
    ).reset_index(drop=True)
    best_name = results.loc[0, "Model"]
    best_model = models[best_name]

    return df, X_test, y_test, models, predictions, results, best_name, best_model


st.title("🌱 AI-Powered Smart Crop Recommendation System")
st.caption(
    "A machine-learning demonstration that recommends crops from soil nutrient "
    "and weather parameters."
)

with st.sidebar:
    st.header("Dataset")
    uploaded_csv = st.file_uploader(
        "Upload a crop recommendation CSV (optional)",
        type=["csv"],
        help="The dashboard uses the included Crop_recommendation.csv when no file is uploaded.",
    )

    st.divider()
    st.markdown("**Models used**")
    st.write("• Decision Tree")
    st.write("• Random Forest (200 trees)")
    st.caption("Both models use an 80:20 stratified train/test split.")


try:
    if uploaded_csv is not None:
        csv_bytes = uploaded_csv.getvalue()
        source_name = uploaded_csv.name
    else:
        project_dir = Path(__file__).parent
        data_path = project_dir / "Crop_recommendation.csv"
        compressed_path = project_dir / "Crop_recommendation.csv.xz"

        if data_path.exists():
            csv_bytes = data_path.read_bytes()
            source_name = data_path.name
        elif compressed_path.exists():
            csv_bytes = lzma.decompress(compressed_path.read_bytes())
            source_name = compressed_path.name + " (decompressed)"
        else:
            st.error(
                "Crop_recommendation.csv or Crop_recommendation.csv.xz was not found. "
                "Upload your CSV using the sidebar."
            )
            st.stop()

    (
        df,
        X_test,
        y_test,
        models,
        predictions,
        results,
        best_name,
        best_model,
    ) = prepare_and_train(csv_bytes)
except Exception as exc:
    st.error(f"Could not prepare the dataset: {exc}")
    st.stop()


with st.sidebar:
    st.success(f"Loaded: {source_name}")
    st.metric("Valid dataset rows", f"{len(df):,}")
    st.metric("Crop categories", int(df[TARGET].nunique()))
    st.metric("Selected model", best_name)


tab_overview, tab_recommend, tab_performance, tab_data = st.tabs(
    ["Overview", "Crop Recommendation", "Model Performance", "Dataset"]
)


with tab_overview:
    st.subheader("Project overview")
    st.write(
        "The model learns patterns between nitrogen (N), phosphorus (P), "
        "potassium (K), temperature, humidity, soil pH and rainfall, and the "
        "crop labels in the supplied dataset."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset records", f"{len(df):,}")
    c2.metric("Input parameters", len(FEATURES))
    c3.metric("Crop categories", int(df[TARGET].nunique()))
    c4.metric("Test records", f"{len(y_test):,}")

    st.subheader("Crop categories in the dataset")
    crop_counts = df[TARGET].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 5))
    crop_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Crop")
    ax.set_ylabel("Number of records")
    ax.set_title("Distribution of Crop Categories")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "This is a dataset-based academic prototype. It does not read live sensor "
        "data or verify field conditions."
    )


with tab_recommend:
    st.subheader("Enter soil and weather conditions")
    st.write(
        "Use values within the ranges represented in the dataset. "
        "The initial values are the dataset medians."
    )

    with st.form("crop_input_form"):
        left, right = st.columns(2)
        input_values = {}

        with left:
            input_values["N"] = st.number_input(
                "Nitrogen (N)",
                min_value=float(df["N"].min()),
                max_value=float(df["N"].max()),
                value=float(df["N"].median()),
                step=1.0,
                help="Nitrogen value using the units represented in the dataset.",
            )
            input_values["P"] = st.number_input(
                "Phosphorus (P)",
                min_value=float(df["P"].min()),
                max_value=float(df["P"].max()),
                value=float(df["P"].median()),
                step=1.0,
            )
            input_values["K"] = st.number_input(
                "Potassium (K)",
                min_value=float(df["K"].min()),
                max_value=float(df["K"].max()),
                value=float(df["K"].median()),
                step=1.0,
            )
            input_values["temperature"] = st.number_input(
                "Temperature (°C)",
                min_value=float(df["temperature"].min()),
                max_value=float(df["temperature"].max()),
                value=float(df["temperature"].median()),
                step=0.1,
                format="%.2f",
            )

        with right:
            input_values["humidity"] = st.number_input(
                "Humidity (%)",
                min_value=float(df["humidity"].min()),
                max_value=float(df["humidity"].max()),
                value=float(df["humidity"].median()),
                step=0.1,
                format="%.2f",
            )
            input_values["ph"] = st.number_input(
                "Soil pH",
                min_value=float(df["ph"].min()),
                max_value=float(df["ph"].max()),
                value=float(df["ph"].median()),
                step=0.1,
                format="%.2f",
            )
            input_values["rainfall"] = st.number_input(
                "Rainfall (mm)",
                min_value=float(df["rainfall"].min()),
                max_value=float(df["rainfall"].max()),
                value=float(df["rainfall"].median()),
                step=0.1,
                format="%.2f",
            )

        submitted = st.form_submit_button(
            "🌾 Recommend Suitable Crop", type="primary", use_container_width=True
        )

    if submitted:
        input_df = pd.DataFrame([input_values], columns=FEATURES)
        predicted_crop = best_model.predict(input_df)[0]
        probabilities = best_model.predict_proba(input_df)[0]
        classes = best_model.classes_
        top_indices = np.argsort(probabilities)[::-1][:3]

        st.success(f"Recommended crop: **{predicted_crop.title()}**")
        st.caption(
            "The percentages below are model probability scores, not guaranteed "
            "success rates or calibrated measures of farming suitability."
        )

        top_rows = [
            {
                "Rank": rank,
                "Crop": str(classes[idx]).title(),
                "Model score (%)": round(float(probabilities[idx]) * 100, 2),
            }
            for rank, idx in enumerate(top_indices, start=1)
        ]
        top_df = pd.DataFrame(top_rows)
        st.dataframe(top_df, hide_index=True, use_container_width=True)

        chart_df = top_df.set_index("Crop")[["Model score (%)"]]
        st.bar_chart(chart_df)

        with st.expander("View the values submitted"):
            st.dataframe(input_df, hide_index=True, use_container_width=True)


with tab_performance:
    st.subheader("Model comparison on the test dataset")
    st.dataframe(
        results.style.format(
            {
                "Accuracy (%)": "{:.2f}",
                "Precision (%)": "{:.2f}",
                "Recall (%)": "{:.2f}",
                "F1-score (%)": "{:.2f}",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.success(f"Selected model based on the highest weighted F1-score: {best_name}")

    st.subheader("Performance metrics")
    metric_chart = results.set_index("Model")[[
        "Accuracy (%)", "Precision (%)", "Recall (%)", "F1-score (%)"
    ]]
    st.bar_chart(metric_chart)

    st.subheader("Confusion matrix")
    y_pred_best = predictions[best_name]
    labels = best_model.classes_
    cm = confusion_matrix(y_test, y_pred_best, labels=labels)
    fig, ax = plt.subplots(figsize=(11, 9))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    display.plot(ax=ax, xticks_rotation=90, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix – {best_name}")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Detailed classification report")
    report = classification_report(
        y_test, y_pred_best, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.round(3), use_container_width=True)

    st.subheader("Feature importance")
    if hasattr(best_model, "feature_importances_"):
        importance_df = pd.DataFrame(
            {
                "Feature": FEATURES,
                "Importance": best_model.feature_importances_,
            }
        ).sort_values("Importance", ascending=False)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(importance_df["Feature"], importance_df["Importance"])
        ax.invert_yaxis()
        ax.set_xlabel("Importance score")
        ax.set_title(f"Feature Importance – {best_name}")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(importance_df.round(4), hide_index=True, use_container_width=True)

    st.caption(
        "Metrics are calculated on a held-out 20% test split with random_state=42. "
        "They measure performance on this dataset, not guaranteed performance in the field."
    )


with tab_data:
    st.subheader("Dataset preview")
    st.write(f"Source file: **{source_name}**")
    st.dataframe(df.head(20), hide_index=True, use_container_width=True)

    st.subheader("Summary statistics")
    st.dataframe(df[FEATURES].describe().round(2), use_container_width=True)

    st.subheader("Download model results")
    results_csv = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download model comparison (CSV)",
        data=results_csv,
        file_name="Model_Performance_Results.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download cleaned dataset (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="Cleaned_Crop_Recommendation.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Academic prototype only. Validate any real-world crop decision with local soil testing "
    "and qualified agricultural guidance."
)
