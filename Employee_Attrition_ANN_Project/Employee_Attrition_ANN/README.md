# Employee Attrition Prediction System (ANN)

An Artificial Neural Network binary-classification project that predicts whether an employee is likely to leave (`Left`) or stay (`Stayed`) using the supplied HR dataset.

## Project structure

```text
Employee_Attrition_ANN/
├── Employee_Attrition_ANN_Project.ipynb
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── Employee Attrition.csv
├── artifacts/                 # created after running notebook
│   ├── ann_model.keras
│   ├── preprocessor.pkl
│   └── model_metadata.json
└── .streamlit/config.toml
```

## Dataset audit

- 59,598 rows and 24 columns.
- Target: `Attrition` (`Stayed` / `Left`).
- Target distribution: 31,260 Stayed (52.45%) and 28,338 Left (47.55%).
- 22 model input features after excluding `Employee ID` and `Attrition`.
- The initial supplied CSV audit found no missing values or duplicate rows.

The project brief lists several columns that are not present in the supplied CSV. This implementation intentionally uses the actual CSV schema and does not fabricate those columns.

## Setup and training

1. Create and activate a Python virtual environment (Python 3.10 or 3.11 recommended).
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Open `Employee_Attrition_ANN_Project.ipynb` in Jupyter or Google Colab.
4. Run all cells from top to bottom. The notebook performs EDA, preprocessing, ANN training, callbacks, dropout/architecture experiments and held-out test evaluation.
5. The last training section saves `artifacts/ann_model.keras`, `artifacts/preprocessor.pkl` and `artifacts/model_metadata.json`.

## Run the Streamlit app

After the artifacts have been generated:

```bash
streamlit run app.py
```

## Target mapping

- `Stayed` = 0
- `Left` = 1

The app displays the model's estimated probability for the `Left` class. The selected classification threshold is learned from validation data in the notebook.

## Important interpretation note

This is an educational decision-support prototype. Associations in the dataset do not establish causes of attrition. Do not use predictions as the sole basis for hiring, promotion, compensation, termination or other employment decisions. Validate the model for fairness, stability and business suitability before any real-world use, and protect employee data.

## Submission checklist

- [ ] Run the notebook and review every output.
- [ ] Record actual test accuracy, precision, recall, F1-score and ROC-AUC in the conclusion.
- [ ] Verify the saved artifacts exist.
- [ ] Run and test the Streamlit app.
- [ ] Add screenshots and explain results in this README if required by the instructor.
- [ ] Push source files and permitted artifacts to GitHub. Do not publish employee-level data unless you have permission.
