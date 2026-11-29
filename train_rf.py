# train_rf.py - Huấn luyện Random Forest (scikit-learn) trên BODMAS
# Đầu vào: data/train_raw.npz, data/val_raw.npz, data/test_raw.npz (từ split_data.py)
# Đầu ra:  models/rf_model.joblib, models/rf_feature_schema.json, reports/rf_test_preds.npz

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# ================= CẤU HÌNH =================
HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
MODEL_DIR = HERE / "models"
REPORT_DIR = HERE / "reports"

SEED, TARGET_FPR, TUNE_ROWS, VERSION = 42, 0.001, 15000, "rf-1.4"
CANDIDATES = [
    {"n_estimators": 150, "max_depth": 15, "min_samples_leaf": 2, "max_features": "sqrt"},
    {"n_estimators": 150, "max_depth": 20, "min_samples_leaf": 1, "max_features": "sqrt"},
    {"n_estimators": 200, "max_depth": 15, "min_samples_leaf": 4, "max_features": "log2"},
    {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 2, "max_features": "sqrt"},
]
# ============================================


def load_npz(path):
    with np.load(path) as d:
        X = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y = d["y"].astype(int)
        orig_idx = d["orig_idx"].astype(int) if "orig_idx" in d else np.arange(len(y))
    return X, y, orig_idx


def pick_threshold(y_va, s_va, target_fpr):
    """Chọn ngưỡng hữu hạn thấp nhất trên val sao cho FPR <= target_fpr."""
    fpr, _, thr = roc_curve(y_va, s_va)
    valid = np.where((fpr <= target_fpr) & np.isfinite(thr))[0]
    return float(thr[valid[-1]]) if len(valid) > 0 else 1.0


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    # 1. Nạp dữ liệu từ data/
    X_tr, y_tr, _ = load_npz(DATA_DIR / "train_raw.npz")
    X_va, y_va, _ = load_npz(DATA_DIR / "val_raw.npz")
    X_te, y_te, orig_te = load_npz(DATA_DIR / "test_raw.npz")

    vt = VarianceThreshold(0.0).fit(X_tr)
    P_tr, P_va = vt.transform(X_tr), vt.transform(X_va)
    print(f"train {X_tr.shape} | val {X_va.shape} | test {X_te.shape} | cột giữ lại: {P_tr.shape[1]}")

    # 2. Tuning nhanh trên tập con phân tầng, chọn PR-AUC cao nhất trên val
    if len(y_tr) > TUNE_ROWS:
        X_sub, _, y_sub, _ = train_test_split(
            P_tr, y_tr, train_size=TUNE_ROWS, stratify=y_tr, random_state=SEED
        )
    else:
        X_sub, y_sub = P_tr, y_tr

    best_ap, best = -1.0, None
    for params in CANDIDATES:
        model = RandomForestClassifier(
            **params, class_weight="balanced", n_jobs=-1, random_state=SEED
        ).fit(X_sub, y_sub)
        ap = average_precision_score(y_va, model.predict_proba(P_va)[:, 1])
        print(f"{params} -> val PR-AUC = {ap:.4f}")
        if ap > best_ap:
            best_ap, best = ap, params

    # 3. Huấn luyện Pipeline hoàn chỉnh (đóng gói luôn nan_to_num) và chọn ngưỡng trên val
    pipe = Pipeline([
        ("clean", FunctionTransformer(np.nan_to_num, kw_args={"nan": 0.0, "posinf": 0.0, "neginf": 0.0})),
        ("vt", VarianceThreshold(0.0)),
        ("rf", RandomForestClassifier(**best, class_weight="balanced", n_jobs=-1, random_state=SEED)),
    ]).fit(X_tr, y_tr)

    s_va = pipe.predict_proba(X_va)[:, 1].astype(np.float32)
    threshold = pick_threshold(y_va, s_va, TARGET_FPR)
    print(f"Cấu hình tốt nhất: {best} | ngưỡng (FPR <= {TARGET_FPR}): {threshold:.4f}")

    # 4. Dự đoán xác suất trên test và lưu 3 file chuẩn cho evaluate.py & app.py
    s_te = pipe.predict_proba(X_te)[:, 1].astype(np.float32)

    joblib.dump(
        {"pipeline": pipe, "threshold": threshold, "version": VERSION, "best_params": best},
        MODEL_DIR / "rf_model.joblib",
        compress=3,
    )

    kept_idx = np.where(pipe.named_steps["vt"].get_support())[0].tolist()
    schema = {
        "model_version": VERSION,
        "n_features_raw": int(X_tr.shape[1]),
        "n_features_kept": len(kept_idx),
        "kept_feature_indices": kept_idx,
        "preprocessing": ["FunctionTransformer(np.nan_to_num -> 0.0)", "VarianceThreshold(0.0)"],
        "class_weight": "balanced",
        "threshold": threshold,
        "target_fpr": TARGET_FPR,
    }
    (MODEL_DIR / "rf_feature_schema.json").write_text(
        json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    np.savez(
        REPORT_DIR / "rf_test_preds.npz",
        y_true=y_te,
        y_score=s_te,
        y_val_true=y_va,
        y_val_score=s_va,
        threshold=np.array(threshold, dtype=np.float32),
        orig_idx=orig_te,
    )
    print("Hoàn tất: models/rf_model.joblib, models/rf_feature_schema.json, reports/rf_test_preds.npz")


if __name__ == "__main__":
    main()