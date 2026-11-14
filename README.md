# PM2.5 Forecasting – CMPE 252 Project

Comparing persistence, Linear Regression, Random Forest, XGBoost and LSTM for PM2.5 forecasting
(Beijing Multi-Site Air Quality dataset, Changping station).

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

In VS Code, select the `.venv` interpreter (or the "Python (cmpe252)" kernel) for the notebooks.

## Data

Download from UCI: https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data
Unzip so that the CSV files are in `data/raw/PRSA_Data_20130301-20170228/`.

Reference repo (Katzman & Shi) is cloned outside this project at
`../reference_Predicting-Beijing-Air-Pollution`.

## Layout

```text
data/raw/          original UCI CSV files (not in git)
data/processed/    cleaned data (not in git)
notebooks/         experiments, run in order (01_, 02_, ...)
results/           figures and result tables
```
