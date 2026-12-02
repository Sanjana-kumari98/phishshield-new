# PhishShield-X

1. `pip install -r requirements.txt`
2. Train (CSV with a URL column and a label column):
   `python train.py data.csv --url-col url --label-col label --phish-value 1`
   This creates `model.keras`, `scaler.pkl`, `metrics.json`.
   (Some datasets use 1 = legitimate; then pass the phishing value, e.g. `--phish-value 0` or `bad`.)
3. Run: `python app.py` and open http://127.0.0.1:5000

Without a trained model the site runs in **demo mode** (rule-based score) so you can test the UI.
