# Working Children Insights — Interactive Web Dashboard

A modern Streamlit web application based on the uploaded `FINAL_COLLAB_UNEMPLOYMENT.ipynb` notebook.

## Important dataset clarification

The notebook's actual dataset and target concern **working-children percentages**, grouped by **Industry**, **Gender**, and **Year**. It does not contain an unemployment-rate target. The dashboard therefore preserves the notebook's actual scope and labels it accurately.

The predictive module follows the notebook's classification setup:

- Target: `1` when `Value` is above the overall median; otherwise `0` (Low/Medium).
- Inputs: `Industry`, `Gender`, and `Year`.
- Encoding: `pandas.get_dummies(..., drop_first=True)`.
- Split: 80% training / 20% testing, stratified, `random_state=42`.
- Models: Decision Tree, Random Forest (100 estimators), Logistic Regression, and Gaussian Naive Bayes.
- Metrics: Accuracy, Precision, Recall, F1-score, confusion matrix, and ROC/AUC.

**The predictive module classifies High vs. Low/Medium. It does not predict an exact percentage or forecast a future year.**

## Run on Windows

1. Install Python 3.10 or newer.
2. Extract this project folder.
3. Open the folder and double-click `run_windows.bat`.
4. Wait for the dependencies to install. Streamlit will open the dashboard in your browser.

You can also run it manually from Command Prompt:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Dataset loading

The app first attempts to download the same source archive referenced by the notebook:

`https://github.com/Kaazuie/Childworkerdataset/archive/refs/heads/main.zip`

If automatic download is unavailable, upload `Working_Children_Cleaned.csv` from the sidebar.

Accepted CSV formats:

1. **Original wide format:** an `Industry` column plus columns whose names end with a four-digit year, such as `Both Sexes 2006`, `Male 2006`, or `Female 2006`.
2. **Cleaned long format:** columns `Industry`, `Value`, `Gender`, and `Year`.

The app excludes the `TOTAL` industry row, converts the source data to long format, and drops incomplete records, following the notebook's preprocessing approach.

## Main sections

- **Overview:** key dataset indicators and a quick summary of the filtered data.
- **Descriptive Analytics:** yearly trends, distributions, industry and gender comparisons, percentage ranges, and summary statistics.
- **Predictive Studio:** interactive input controls and a selected-model classification with class probabilities.
- **Model Performance:** live metric comparison, confusion matrix, and ROC curves.
- **Data Explorer:** searchable, filterable records and CSV export.

## Notes

- The saved baseline metrics shown when no dataset is available are copied from the notebook's recorded output. They are not recomputed until a dataset is loaded.
- When data is loaded, all model metrics are retrained and recalculated using the notebook's split settings.
- This is an educational analytics dashboard, not a causal model or a real-world child-protection risk assessment.
