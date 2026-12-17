# MuleGuard

MuleGuard is a Python project for exploring money-mule detection with transaction-risk rules, a Streamlit dashboard, graph analysis, model-training utilities, and synthetic data generation.

## Data

The large external research datasets and generated alert CSVs are intentionally not included. The risk-report demo uses the small sample at `data/transactions.csv`.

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

The dashboard needs generated alert data. After placing the transaction dataset at `data/external/li_medium.csv`, generate it with:

```bash
python model/pipeline.py score --data data/external/li_medium.csv --model model/mule_model.pkl --out-dir data/alerts
```

Generated CSV files under `data/alerts/` are excluded from Git.

Run the account risk report:

```bash
python main.py
```

Run commands from the repository root. To collaborate, create a feature branch and open a pull request against `main`.
