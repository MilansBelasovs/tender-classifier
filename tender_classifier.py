"""
Tender Classifier — full end-to-end ML pipeline in one file
Run: python tender_classifier.py
"""

import sqlite3
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# 1. SAMPLE DATA
# ─────────────────────────────────────────────

RAW_DATA = [
    ("Road resurfacing project phase 2", "Asphalt laying and road marking for municipal highways", "Construction"),
    ("Bridge structural assessment", "Inspection and load testing of aging concrete bridges", "Construction"),
    ("School building renovation", "Refurbishment of classrooms and installation of fire exits", "Construction"),
    ("New office complex foundation works", "Excavation and concrete pouring for commercial building", "Construction"),
    ("Pedestrian walkway construction", "Design and build of covered walkway between transport hubs", "Construction"),
    ("ERP system implementation", "Deployment of enterprise resource planning software across departments", "IT"),
    ("Cybersecurity audit and penetration testing", "Assessment of network vulnerabilities and security posture", "IT"),
    ("Cloud migration services", "Migration of on-premise infrastructure to AWS or Azure", "IT"),
    ("IT helpdesk support contract", "First and second line technical support for 500 staff users", "IT"),
    ("Data warehouse development", "Design and implementation of centralised analytics platform", "IT"),
    ("HVAC maintenance contract", "Scheduled servicing of heating, ventilation and air conditioning units", "Maintenance"),
    ("Elevator inspection and repair", "Annual safety checks and on-call repair for 30 lifts", "Maintenance"),
    ("Grounds maintenance services", "Grass cutting, hedge trimming and litter collection for public parks", "Maintenance"),
    ("Facility cleaning contract", "Daily cleaning of government offices across three locations", "Maintenance"),
    ("Electrical maintenance framework", "Reactive and planned electrical repairs for public buildings", "Maintenance"),
    ("Strategic communications advisory", "Support for public sector communications strategy and media relations", "Consulting"),
    ("Change management consultancy", "Organisational transformation support for restructuring programme", "Consulting"),
    ("Financial risk assessment", "Independent review of procurement and financial control frameworks", "Consulting"),
    ("Legal advisory services framework", "Provision of legal counsel for contracts and regulatory matters", "Consulting"),
    ("HR policy development", "Review and update of human resources policies and procedures", "Consulting"),
    ("Supply of surgical gloves and PPE", "Procurement of disposable gloves, masks and gowns for hospitals", "Medical"),
    ("MRI scanner maintenance contract", "Preventive and corrective maintenance for radiology equipment", "Medical"),
    ("Pharmaceutical supply framework", "Supply of generic medicines and vaccines to regional health clinics", "Medical"),
    ("Patient transport services", "Non-emergency ambulance and wheelchair-accessible transport", "Medical"),
    ("Mental health support services", "Community-based counselling and crisis intervention services", "Medical"),
]

# ─────────────────────────────────────────────
# 2. STORE IN SQLITE
# ─────────────────────────────────────────────

def create_database(data):
    conn = sqlite3.connect(":memory:")  # use ":memory:" to keep it portable; swap to "tenders.db" to persist
    conn.execute("""
        CREATE TABLE tenders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            description TEXT,
            sector TEXT
        )
    """)
    conn.executemany("INSERT INTO tenders (title, description, sector) VALUES (?, ?, ?)", data)
    conn.commit()
    print(f"[DB] {len(data)} tenders stored in SQLite.")
    return conn

# ─────────────────────────────────────────────
# 3. LOAD & PREPROCESS
# ─────────────────────────────────────────────

def load_and_preprocess(conn):
    df = pd.read_sql("SELECT * FROM tenders", conn)
    df["text"] = (df["title"] + " " + df["description"]).str.lower().str.strip()
    print(f"[Data] Loaded {len(df)} rows. Sectors: {df['sector'].value_counts().to_dict()}")
    return df

# ─────────────────────────────────────────────
# 4. TRAIN
# ─────────────────────────────────────────────

def train(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["sector"],
        test_size=0.2, random_state=42, stratify=df["sector"]
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=500)),
    ])

    pipeline.fit(X_train, y_train)
    print("[Train] Model trained.")
    return pipeline, X_test, y_test

# ─────────────────────────────────────────────
# 5. EVALUATE
# ─────────────────────────────────────────────

def evaluate(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    print("\n[Evaluation]\n")
    print(classification_report(y_test, y_pred))

    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, xticks_rotation=45)
    disp.ax_.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=120)
    print("[Eval] Confusion matrix saved to confusion_matrix.png")
    plt.close()

# ─────────────────────────────────────────────
# 6. TOP FEATURES PER CLASS
# ─────────────────────────────────────────────

def show_top_features(pipeline, n=5):
    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()

    print("\n[Top features per sector]")
    for i, cls in enumerate(clf.classes_):
        top_idx = clf.coef_[i].argsort()[-n:][::-1]
        top_words = [feature_names[j] for j in top_idx]
        print(f"  {cls:<14} → {', '.join(top_words)}")

# ─────────────────────────────────────────────
# 7. SAVE MODEL
# ─────────────────────────────────────────────

def save_model(pipeline, path="classifier.joblib"):
    joblib.dump(pipeline, path)
    print(f"\n[Save] Model saved to {path}")

# ─────────────────────────────────────────────
# 8. PREDICT (CLI-style)
# ─────────────────────────────────────────────

def predict(pipeline, texts):
    print("\n[Predictions]")
    for text in texts:
        label = pipeline.predict([text.lower()])[0]
        proba = pipeline.predict_proba([text.lower()])[0]
        confidence = max(proba) * 100
        print(f"  \"{text}\"")
        print(f"   → {label} ({confidence:.1f}% confidence)\n")

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    conn       = create_database(RAW_DATA)
    df         = load_and_preprocess(conn)
    model, X_test, y_test = train(df)
    evaluate(model, X_test, y_test)
    show_top_features(model)
    save_model(model)

    # ── Try your own descriptions here ──
    predict(model, [
        "Annual servicing of boilers and plumbing systems",
        "Development of a new patient records management system",
        "Supply of bandages and medical consumables",
        "Consultation on public procurement reform strategy",
        "Construction of a new primary school gymnasium",
    ])
