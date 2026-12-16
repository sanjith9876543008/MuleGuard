# MuleGuard

MuleGuard is a Python project for exploring money-mule detection with transaction-risk rules, a Streamlit dashboard, graph analysis, model-training utilities, and synthetic data generation.

## Data

The large external research datasets and derived feature arrays are intentionally not included. The dashboard and risk-report demo use the small sample at `data/transactions.csv`.

To run experiments that read `data/external/li_medium.csv`, obtain that dataset separately and place it under `data/external/`. Files in `data/external/` are excluded from Git.

## Setup

```bash
git clone https://github.com/sanjith9876543008/MuleGuard.git
cd MuleGuard
python -m venv .venv
```

Activate the virtual environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

Start the dashboard:

```bash
streamlit run dashboard/app.py
```

Run the account risk report:

```bash
python main.py
```

Run commands from the repository root. To collaborate, create a feature branch and open a pull request against `main`.
