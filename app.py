"""Root Streamlit entry point.

The full application and its model artifacts live in the project subfolder.
Run from the repository root with: streamlit run app.py
"""
from pathlib import Path
import runpy

APP_PATH = (
    Path(__file__).resolve().parent
    / "Employee_Attrition_ANN_Project"
    / "Employee_Attrition_ANN"
    / "app.py"
)

if not APP_PATH.is_file():
    raise FileNotFoundError(f"Streamlit application not found: {APP_PATH}")

runpy.run_path(str(APP_PATH), run_name="__main__")
