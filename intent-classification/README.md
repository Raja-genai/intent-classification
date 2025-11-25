# Intent Classification Model (NLP, ML)

Simple intent classification pipeline using TF-IDF + Logistic Regression.

## What is included
- `data/` sample CSV of customer queries and intents
- `train_intent.py` training script (produces `models/intent_model.joblib`)
- `infer_intent.py` inference script
- `requirements.txt` python dependencies
- `README.md` (this file)

## Quick start (run locally)
1. Create virtualenv:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Train:
   ```bash
   python train_intent.py --data data/sample_queries.csv --model_out models/intent_model.joblib
   ```

3. Inference:
   ```bash
   python infer_intent.py --model models/intent_model.joblib --text "I can't make a payment"
   ```

## Notes
- The sample dataset is small and synthetic. Replace `data/sample_queries.csv` with your real labeled dataset for better results.
- You can push this folder to GitHub with `git init` and `git add .` then `git commit` and `git push`.
