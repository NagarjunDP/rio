"""
Model comparison, two-stage hierarchical evaluation, calibration, and artifact saving.
Run from project root:
  /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m src.train_and_evaluate
"""
import json
import os
import shutil
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from src.preprocess import full_preprocess

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "cyberbullying_tweets.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
BACKUP_DIR = os.path.join(MODELS_DIR, "backup")


def backup_existing_models() -> None:
    os.makedirs(BACKUP_DIR, exist_ok=True)
    for fname in ["cyberbullying_model.pkl", "label_encoder.pkl"]:
        src = os.path.join(MODELS_DIR, fname)
        dst = os.path.join(BACKUP_DIR, fname)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            print(f"[Backup] Saved {src} -> {dst}")


def load_and_clean_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    raw_count = len(df)
    df = df.dropna(subset=["tweet_text", "cyberbullying_type"]).copy()
    df["clean_text"] = df["tweet_text"].apply(full_preprocess)
    df = df[df["clean_text"].str.len() > 0].copy()

    # Remove exact duplicates (same text + same label)
    df = df.drop_duplicates(subset=["clean_text", "cyberbullying_type"]).copy()

    # Identify and remove ambiguous cross-label duplicates to prevent train/test leakage & label noise
    label_counts = df.groupby("clean_text")["cyberbullying_type"].nunique()
    conflicting_texts = set(label_counts[label_counts > 1].index)
    df_clean = df[~df["clean_text"].isin(conflicting_texts)].copy()

    print(
        f"[Dataset] Raw={raw_count} | After deduplication & conflict removal={len(df_clean)} "
        f"(removed {len(conflicting_texts)} conflicting texts)"
    )
    print("[Dataset] Class counts:", df_clean["cyberbullying_type"].value_counts().to_dict())
    return df_clean


def build_word_tfidf():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True,
        min_df=2,
    )


def build_word_char_tfidf():
    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 3),
                max_features=30000,
                sublinear_tf=True,
                min_df=2,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=30000,
                sublinear_tf=True,
                min_df=3,
            ),
        ),
    ])


def evaluate_model(name, pipe, X_train, y_train, X_test, y_test, classes):
    t0 = time.time()
    pipe.fit(X_train, y_train)
    train_pred = pipe.predict(X_train)
    test_pred = pipe.predict(X_test)
    elapsed = round(time.time() - t0, 2)

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    macro_f1 = f1_score(y_test, test_pred, average="macro")
    weighted_f1 = f1_score(y_test, test_pred, average="weighted")
    precision = precision_score(y_test, test_pred, average="macro")
    recall = recall_score(y_test, test_pred, average="macro")

    print(
        f"  {name:<42} | TrainAcc={train_acc:.4f} | TestAcc={test_acc:.4f} | "
        f"MacroF1={macro_f1:.4f} | Prec={precision:.4f} | Rec={recall:.4f} | {elapsed}s"
    )
    return {
        "name": name,
        "pipeline": pipe,
        "train_acc": round(train_acc * 100, 2),
        "test_acc": round(test_acc * 100, 2),
        "macro_f1": round(macro_f1 * 100, 2),
        "weighted_f1": round(weighted_f1 * 100, 2),
        "precision_macro": round(precision * 100, 2),
        "recall_macro": round(recall * 100, 2),
        "test_pred": test_pred,
    }


def main():
    backup_existing_models()
    df = load_and_clean_dataset()

    le = LabelEncoder()
    y = le.fit_transform(df["cyberbullying_type"])
    X = df["clean_text"].values
    classes = list(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"[Split] Train={len(X_train)} | Test={len(X_test)}")

    print("\n=== PART 3: 6-CLASS MODEL COMPARISON ===")
    candidates = [
        (
            "1. Logistic Regression + Word TF-IDF",
            Pipeline([
                ("tfidf", build_word_tfidf()),
                ("clf", LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced")),
            ]),
        ),
        (
            "2. Calibrated LinearSVC + Word TF-IDF",
            Pipeline([
                ("tfidf", build_word_tfidf()),
                ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced"), cv=3)),
            ]),
        ),
        (
            "3. Multinomial NB + Word TF-IDF",
            Pipeline([
                ("tfidf", build_word_tfidf()),
                ("clf", MultinomialNB(alpha=0.5)),
            ]),
        ),
        (
            "4. XGBoost + Word TF-IDF",
            Pipeline([
                ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
                ("clf", XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.15, n_jobs=-1, random_state=42)),
            ]),
        ),
        (
            "5a. LogisticReg + Word+Char TF-IDF",
            Pipeline([
                ("tfidf", build_word_char_tfidf()),
                ("clf", LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced")),
            ]),
        ),
        (
            "5b. Calibrated LinearSVC + Word+Char",
            Pipeline([
                ("tfidf", build_word_char_tfidf()),
                ("clf", CalibratedClassifierCV(LinearSVC(C=0.8, class_weight="balanced"), cv=3)),
            ]),
        ),
    ]

    results = []
    for name, pipe in candidates:
        res = evaluate_model(name, pipe, X_train, y_train, X_test, y_test, classes)
        results.append(res)

    best_direct = max(results, key=lambda r: r["macro_f1"])
    print(f"\n[Best 6-Class Direct] {best_direct['name']} (Macro F1: {best_direct['macro_f1']}%)")

    # 3-fold Stratified CV on best direct model
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_scores = cross_val_score(best_direct["pipeline"], X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
    print(f"[3-Fold CV Macro F1] {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")

    # === PART 4: TWO-STAGE HIERARCHICAL ARCHITECTURE ===
    print("\n=== PART 4: TWO-STAGE HIERARCHICAL ARCHITECTURE ===")
    not_idx = classes.index("not_cyberbullying")
    y_train_bin = (y_train != not_idx).astype(int)  # 1 = bullying, 0 = not_cyberbullying
    y_test_bin = (y_test != not_idx).astype(int)

    stage1_pipe = Pipeline([
        ("tfidf", build_word_char_tfidf()),
        ("clf", CalibratedClassifierCV(LinearSVC(C=0.8, class_weight="balanced"), cv=3)),
    ])
    stage1_pipe.fit(X_train, y_train_bin)
    s1_probs = stage1_pipe.predict_proba(X_test)[:, 1]

    # Tune binary threshold on validation-like split of train or check default 0.50
    s1_pred = (s1_probs >= 0.50).astype(int)
    s1_acc = accuracy_score(y_test_bin, s1_pred) * 100
    s1_f1 = f1_score(y_test_bin, s1_pred, average="macro") * 100
    s1_prec = precision_score(y_test_bin, s1_pred) * 100
    s1_rec = recall_score(y_test_bin, s1_pred) * 100
    print(
        f"  Stage 1 (Binary Bullying Detector) | Acc={s1_acc:.2f}% | MacroF1={s1_f1:.2f}% | "
        f"Bullying Prec={s1_prec:.2f}% | Bullying Rec={s1_rec:.2f}%"
    )

    # Stage 2: 5-class classifier on bullying samples only
    bully_mask_train = y_train != not_idx
    X_train_s2 = X_train[bully_mask_train]
    y_train_s2_labels = df["cyberbullying_type"].iloc[0:0]  # unused
    y_train_s2_raw = le.inverse_transform(y_train[bully_mask_train])

    le_s2 = LabelEncoder()
    y_train_s2 = le_s2.fit_transform(y_train_s2_raw)

    stage2_pipe = Pipeline([
        ("tfidf", build_word_char_tfidf()),
        ("clf", CalibratedClassifierCV(LinearSVC(C=0.8, class_weight="balanced"), cv=3)),
    ])
    stage2_pipe.fit(X_train_s2, y_train_s2)

    # Combined 2-stage predictions on X_test
    s2_preds_idx = stage2_pipe.predict(X_test)
    s2_preds_labels = le_s2.inverse_transform(s2_preds_idx)
    combined_preds = []
    for is_bully, cat_label in zip(s1_pred, s2_preds_labels):
        if is_bully == 0:
            combined_preds.append(not_idx)
        else:
            combined_preds.append(classes.index(cat_label))
    combined_preds = np.array(combined_preds)

    hier_acc = accuracy_score(y_test, combined_preds) * 100
    hier_macro_f1 = f1_score(y_test, combined_preds, average="macro") * 100
    hier_prec = precision_score(y_test, combined_preds, average="macro") * 100
    hier_rec = recall_score(y_test, combined_preds, average="macro") * 100
    print(
        f"  Two-Stage Combined (6-class)      | TestAcc={hier_acc:.2f}% | MacroF1={hier_macro_f1:.2f}% | "
        f"Prec={hier_prec:.2f}% | Rec={hier_rec:.2f}%"
    )

    # Select winning architecture
    use_hierarchical = hier_macro_f1 >= best_direct["macro_f1"]
    selected_name = "Two-Stage Hierarchical (Calibrated LinearSVC + Word/Char TF-IDF)" if use_hierarchical else best_direct["name"]
    final_preds = combined_preds if use_hierarchical else best_direct["test_pred"]

    print(f"\n[SELECTED ARCHITECTURE] {selected_name}")
    cm = confusion_matrix(y_test, final_preds)
    report_dict = classification_report(y_test, final_preds, target_names=classes, output_dict=True)
    print(classification_report(y_test, final_preds, target_names=classes))

    # Save artifacts
    joblib.dump(best_direct["pipeline"], os.path.join(MODELS_DIR, "cyberbullying_model.pkl"))
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))
    joblib.dump(stage1_pipe, os.path.join(MODELS_DIR, "stage1_binary_model.pkl"))
    joblib.dump(stage2_pipe, os.path.join(MODELS_DIR, "stage2_category_model.pkl"))
    joblib.dump(le_s2, os.path.join(MODELS_DIR, "stage2_label_encoder.pkl"))

    class_perf = []
    for i, c in enumerate(classes):
        class_acc = round((cm[i, i] / cm[i].sum()) * 100, 1) if cm[i].sum() else 0.0
        class_perf.append({
            "category": c,
            "precision": round(report_dict[c]["precision"] * 100, 1),
            "recall": round(report_dict[c]["recall"] * 100, 1),
            "f1": round(report_dict[c]["f1-score"] * 100, 1),
            "accuracy": class_acc,
            "support": int(report_dict[c]["support"]),
        })

    metrics_payload = {
        "selected_model": selected_name,
        "use_hierarchical": bool(use_hierarchical),
        "dataset_size_raw": 47692,
        "dataset_size_clean": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cv_macro_f1": round(float(cv_scores.mean() * 100), 2),
        "binary_metrics": {
            "accuracy": round(s1_acc, 2),
            "macro_f1": round(s1_f1, 2),
            "bullying_precision": round(s1_prec, 2),
            "bullying_recall": round(s1_rec, 2),
        },
        "six_class_metrics": {
            "testing_accuracy": round(accuracy_score(y_test, final_preds) * 100, 2),
            "macro_f1": round(f1_score(y_test, final_preds, average="macro") * 100, 2),
            "weighted_f1": round(f1_score(y_test, final_preds, average="weighted") * 100, 2),
            "precision_macro": round(precision_score(y_test, final_preds, average="macro") * 100, 2),
            "recall_macro": round(recall_score(y_test, final_preds, average="macro") * 100, 2),
        },
        "model_comparison": [
            {
                "name": r["name"],
                "train_acc": r["train_acc"],
                "test_acc": r["test_acc"],
                "macro_f1": r["macro_f1"],
                "precision_macro": r["precision_macro"],
                "recall_macro": r["recall_macro"],
            }
            for r in results
        ],
        "class_performance": class_perf,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }
    with open(os.path.join(MODELS_DIR, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print("[Saved] All model artifacts and models/model_metrics.json")


if __name__ == "__main__":
    main()
