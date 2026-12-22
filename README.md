# Employee Attrition Prediction System (ANN)

An end-to-end Artificial Neural Network project for binary classification: estimate whether an employee belongs to the **Left** or **Stayed** class using the supplied HR dataset.

> **Educational project:** Model predictions are statistical estimates, not causal explanations or employment recommendations. Do not use them as the sole basis for hiring, promotion, compensation, performance management or termination decisions.

## Project overview

- **Domain:** Human Resources / Workforce Analytics
- **Problem:** Binary classification
- **Target:** `Attrition`
- **Target mapping:** `Stayed = 0`, `Left = 1`
- **Dataset:** 59,598 rows × 24 columns
- **Model inputs:** 22 columns after excluding `Employee ID` and `Attrition`
- **Target distribution:** 31,260 Stayed (52.45%) and 28,338 Left (47.55%)

The project brief's illustrative feature list differs from the supplied CSV. This implementation intentionally uses the actual CSV columns and does not invent missing fields.

## Repository structure

```text
Employee_Attrition_ANN/
├── app.py                         # Streamlit Cloud entry point
├── requirements.txt               # Root deployment dependencies
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
└── Employee_Attrition_ANN_Project/
    └── Employee_Attrition_ANN/
        ├── Employee_Attrition_ANN_Project.ipynb
        ├── app.py                 # Full Streamlit application
        ├── requirements.txt       # Matching dependencies for local use
        ├── README.md
        ├── data/
        │   └── Employee Attrition.csv
        └── artifacts/
            ├── ann_model.keras
            ├── preprocessor.pkl
            └── model_metadata.json
```

The root `app.py` is a small launcher for the full application in the project folder. Keeping this entry point at the repository root makes Streamlit Community Cloud configuration straightforward.

## Run locally

Use **Python 3.11** in a virtual environment.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The application loads the trained model, fitted preprocessor and metadata from the existing `artifacts/` directory. If those files are missing, run the notebook through its final artifact-saving section first.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select **Create app** and choose this repository.
4. Select branch **main**.
5. Set the **Main file path** to `app.py` (the root launcher).
6. In Advanced settings, select **Python 3.11**.
7. Deploy and wait for the build to complete.
8. Test the application with several inputs and confirm that a prediction and probability are displayed.

The root `requirements.txt` is used for the deployment. No API keys or secrets are required by this application.

## Model evaluation currently recorded

The repository's `artifacts/model_metadata.json` currently records the following held-out test metrics for the selected `ann_dropout_20` experiment:

| Metric | Recorded value |
|---|---:|
| Accuracy | 74.28% |
| Precision — Left | 69.43% |
| Recall — Left | 82.02% |
| F1-score — Left | 75.20% |
| ROC-AUC | 84.48% |
| Validation-selected threshold | 0.44 |

These values are copied from the saved model metadata; they are not a claim that the model was retrained during deployment preparation. Re-run the notebook to reproduce and independently verify the metrics.

## Notebook workflow

The notebook follows the instructor's ANN workflow:

1. Objective and problem understanding
2. Library imports and data understanding
3. Exploratory data analysis
4. Preprocessing and stratified train/validation/test split
5. ANN architecture and compilation
6. Training and callbacks
7. Dropout and architecture experiments
8. Test-set evaluation and interpretation
9. Saving the model and preprocessing pipeline
10. Streamlit deployment

## Important data and model notes

- `Employee ID` is an identifier and is excluded from model inputs.
- The preprocessor is fitted on training data only and reused unchanged for validation, test and app inference.
- The decision threshold is selected using validation data, not the held-out test set.
- The Streamlit app applies the same fitted preprocessing pipeline and feature order used during training.
- The CSV is included for reproducibility. Confirm you have permission to publish it before keeping the repository public. If it contains confidential or identifiable employee information, remove it from the public repository and use an appropriately secured data source.

## Limitations

This dataset may not represent other organisations or future employee populations. Observed associations do not prove causation. The project has not established fairness, calibration, stability or operational suitability for real HR decisions. Treat the application as an academic demonstration only.
