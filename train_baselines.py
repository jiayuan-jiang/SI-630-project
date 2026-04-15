import pandas as pd
import numpy as np
import json, os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score

SEED     = 42
DATA_CSV = "./data/data.csv"
OUT      = "./reports/baselines.json"

os.makedirs("reports", exist_ok=True)
np.random.seed(SEED)

# ── data (same split as DeBERTa)
df = pd.read_csv(DATA_CSV, on_bad_lines="skip", engine="python")[["text", "outage"]].dropna()
df = df.rename(columns={"outage": "label"})
df["label"] = df["label"].astype(int)

outage_df    = df[df["label"] == 1].sample(n=6000, random_state=SEED)
no_outage_df = df[df["label"] == 0].sample(n=6000, random_state=SEED)
train_out, test_out = train_test_split(outage_df,    test_size=2000, random_state=SEED)
train_no,  test_no  = train_test_split(no_outage_df, test_size=2000, random_state=SEED)
train_df = pd.concat([train_out, train_no]).sample(frac=1, random_state=SEED).reset_index(drop=True)
test_df  = pd.concat([test_out,  test_no]).sample(frac=1, random_state=SEED).reset_index(drop=True)

# ── TF-IDF features
tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True)
X_train = tfidf.fit_transform(train_df["text"])
X_test  = tfidf.transform(test_df["text"])
y_train = train_df["label"].values
y_test  = test_df["label"].values

# ── models
models = {
    "LR":   LogisticRegression(max_iter=1000, random_state=SEED),
    "SVM":  CalibratedClassifierCV(LinearSVC(max_iter=2000, random_state=SEED)),
    "GBM":  GradientBoostingClassifier(n_estimators=200, random_state=SEED),
}

results = {}
for name, clf in models.items():
    print(f"Training {name} ...")
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, preds,
                 target_names=["Non-Outage", "Outage"],
                 digits=4, output_dict=True, zero_division=0)
    results[name] = {
        "report":   report,
        "roc_auc":  round(roc_auc_score(y_test, probs), 4),
        "pr_auc":   round(average_precision_score(y_test, probs), 4),
    }
    print(classification_report(y_test, preds,
          target_names=["Non-Outage", "Outage"], digits=4, zero_division=0))
    print(f"  ROC-AUC={results[name]['roc_auc']}  PR-AUC={results[name]['pr_auc']}\n")

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved to {OUT}")
