# train_logreg.py - Huấn luyện Baseline Logistic Regression (scikit-learn) trên BODMAS
# Đầu vào: data/train_raw.npz, data/val_raw.npz, data/test_raw.npz (từ split_data.py)
# Đầu ra:  models/logreg_model.joblib, models/logreg_feature_schema.json, reports/logreg_test_preds.npz

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

import joblib
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# ================= CẤU HÌNH =================
HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
MODEL_DIR = HERE / "models"
REPORT_DIR = HERE / "reports"

SEED, TARGET_FPR, VERSION = 42, 0.001, "logreg-1.1"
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

    # 1. Nạp dữ liệu chung từ data/
    X_tr, y_tr, _ = load_npz(DATA_DIR / "train_raw.npz")
    X_va, y_va, _ = load_npz(DATA_DIR / "val_raw.npz")
    X_te, y_te, orig_te = load_npz(DATA_DIR / "test_raw.npz")
    print(f"train {X_tr.shape} | val {X_va.shape} | test {X_te.shape}")

    # 2. Huấn luyện Pipeline (đóng gói luôn nan_to_num để app.py gọi trực tiếp)
    pipe = Pipeline([
        ("clean", FunctionTransformer(np.nan_to_num, kw_args={"nan": 0.0, "posinf": 0.0, "neginf": 0.0})),
        ("log", FunctionTransformer(np.arcsinh)),
        ("vt", VarianceThreshold(0.0)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, random_state=SEED)),
    ]).fit(X_tr, y_tr)

    # 3. Chọn ngưỡng trên val sao cho FPR <= 0.5% và dự đoán trên test
    s_va = pipe.predict_proba(X_va)[:, 1].astype(np.float32)
    threshold = pick_threshold(y_va, s_va, TARGET_FPR)
    print(f"Ngưỡng chọn trên val (FPR <= {TARGET_FPR}): {threshold:.4f}")

    s_te = pipe.predict_proba(X_te)[:, 1].astype(np.float32)

    # 4. Lưu 3 file chuẩn cho evaluate.py và app.py
    joblib.dump(
        {"pipeline": pipe, "threshold": threshold, "version": VERSION},
        MODEL_DIR / "logreg_model.joblib",
        compress=3,
    )

    kept_idx = np.where(pipe.named_steps["vt"].get_support())[0].tolist()
    schema = {
        "model_version": VERSION,
        "n_features_raw": int(X_tr.shape[1]),
        "n_features_kept": len(kept_idx),
        "kept_feature_indices": kept_idx,
        "preprocessing": [
            "FunctionTransformer(np.nan_to_num -> 0.0)",
            "FunctionTransformer(np.arcsinh)",
            "VarianceThreshold(0.0)",
            "StandardScaler(fit on train)",
        ],
        "threshold": threshold,
        "target_fpr": TARGET_FPR,
    }
    (MODEL_DIR / "logreg_feature_schema.json").write_text(
        json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    np.savez(
        REPORT_DIR / "logreg_test_preds.npz",
        y_true=y_te,
        y_score=s_te,
        y_val_true=y_va,
        y_val_score=s_va,
        threshold=np.array(threshold, dtype=np.float32),
        orig_idx=orig_te,
    )
    print("Hoàn tất: models/logreg_model.joblib, models/logreg_feature_schema.json, reports/logreg_test_preds.npz")


if __name__ == "__main__":
    main()