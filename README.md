# Tender Classifier

Classifies public tender descriptions into sectors using TF-IDF + Logistic Regression.

**Sectors:** Construction · IT · Maintenance · Consulting · Medical

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python tender_classifier.py
```

This will train the model, evaluate it, and print predictions for sample tenders.
To classify your own tenders, edit the list at the bottom of `tender_classifier.py`.
