# evaluate.py - Đánh giá và so sánh 3 mô hình (LogReg, Random Forest, LightGBM) theo đề bài
# Đầu vào: reports/*_test_preds.npz + data/bodmas_metadata.csv
# Đầu ra:  evaluation/model_comparison.csv, evaluation/<model>_error_analysis.csv,
#          evaluation/roc_pr_curves.png, evaluation/confusion_matrices.png

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
REPORT_DIR = HERE / "reports"
OUT_DIR = HERE / "evaluation"
MODELS = [("logreg", "Logistic Regression"), ("rf", "Random Forest"), ("lgbm", "LightGBM")]


def compute_metrics(y_true, y_score, threshold):
    pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "fpr": round(float(fpr), 5),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }, pred


def save_error_analysis(y_true, y_score, pred, orig_idx, meta_df, out_path, top_k=10):
    """Xuất 10 FP và 10 FN (ưu tiên lỗi thật; dòng bù cận biên gắn nhãn *_near_miss)."""
    fp = np.where((y_true == 0) & (pred == 1))[0]
    fp = fp[np.argsort(-y_score[fp])][:top_k]
    fp_near = np.array([], dtype=int)
    if len(fp) < top_k:
        tn = np.where((y_true == 0) & (pred == 0))[0]
        fp_near = tn[np.argsort(-y_score[tn])][: top_k - len(fp)]

    fn = np.where((y_true == 1) & (pred == 0))[0]
    fn = fn[np.argsort(y_score[fn])][:top_k]
    fn_near = np.array([], dtype=int)
    if len(fn) < top_k:
        tp = np.where((y_true == 1) & (pred == 1))[0]
        fn_near = tp[np.argsort(y_score[tp])][: top_k - len(fn)]

    idx = np.r_[fp, fp_near, fn, fn_near]
    types = (
        ["FP"] * len(fp)
        + ["FP_near_miss"] * len(fp_near)
        + ["FN"] * len(fn)
        + ["FN_near_miss"] * len(fn_near)
    )
    df = pd.DataFrame({
        "orig_idx": orig_idx[idx],
        "type": types,
        "true_label": y_true[idx],
        "score": np.round(y_score[idx], 4),
        "predicted": pred[idx],
        "is_error": pred[idx] != y_true[idx],
    })
    if meta_df is not None:
        sub = meta_df.iloc[orig_idx[idx]].reset_index(drop=True)
        for col in ("sha", "timestamp", "family"):
            if col in sub.columns:
                df[col] = sub[col].values
    df.to_csv(out_path, index=False)


def main():
    OUT_DIR.mkdir(exist_ok=True)

    # 1. Nạp kết quả 3 mô hình từ reports/ và kiểm tra cùng tập test
    loaded = []
    for key, label in MODELS:
        path = REPORT_DIR / f"{key}_test_preds.npz"
        if path.exists():
            with np.load(path) as f:
                loaded.append((key, label, {k: f[k] for k in f.files}))
    if not loaded:
        raise FileNotFoundError("Chưa có file reports/*_test_preds.npz nào.")

    ref_y, ref_idx = loaded[0][2]["y_true"], loaded[0][2]["orig_idx"]
    for key, _, d in loaded[1:]:
        assert np.array_equal(d["y_true"], ref_y) and np.array_equal(d["orig_idx"], ref_idx), f"Lệch tập test ở {key}!"

    meta_path = DATA_DIR / "bodmas_metadata.csv"
    meta_df = pd.read_csv(meta_path) if meta_path.exists() else None

    # 2. Tính 6 chỉ số (mốc mặc định 0.5 vs mốc FPR <= 0.1%) và xuất 10 FP / 10 FN
    rows, cms = [], []
    for key, label, d in loaded:
        y_te, s_te, orig_te = d["y_true"].astype(int), d["y_score"].astype(float), d["orig_idx"].astype(int)
        thr = float(d["threshold"])

        m_def, _ = compute_metrics(y_te, s_te, 0.5)
        m_opt, pred_opt = compute_metrics(y_te, s_te, thr)
        rows.append({"model": label, "setting": "threshold=0.5", **m_def})
        rows.append({"model": label, "setting": "FPR<=0.1%", **m_opt})
        cms.append((label, m_opt))

        save_error_analysis(y_te, s_te, pred_opt, orig_te, meta_df, OUT_DIR / f"{key}_error_analysis.csv")

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    print(comp_df.to_string(index=False))

    # 3. Vẽ ROC Curve & PR Curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for _, label, d in loaded:
        y_te, s_te = d["y_true"], d["y_score"]
        fpr, tpr, _ = roc_curve(y_te, s_te)
        prec, rec, _ = precision_recall_curve(y_te, s_te)
        axes[0].plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(y_te, s_te):.4f})")
        axes[1].plot(rec, prec, label=f"{label} (PR-AUC={average_precision_score(y_te, s_te):.4f})")

    axes[0].axvline(0.001, color="crimson", linestyle="--", label="FPR=0.1%")
    axes[0].set(xlim=(-0.002, 0.05), ylim=(0.5, 1.01), xlabel="FPR", ylabel="Recall", title="ROC Curve (FPR 0–5%)")
    axes[1].set(xlim=(0, 1.01), ylim=(0.5, 1.01), xlabel="Recall", ylabel="Precision", title="PR Curve")
    for ax in axes:
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # 4. Vẽ Confusion Matrix tại ngưỡng FPR <= 0.1%
    fig, axes = plt.subplots(1, len(cms), figsize=(4.5 * len(cms), 4))
    if len(cms) == 1:
        axes = [axes]
    for ax, (label, m) in zip(axes, cms):
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Benign", "Malware"], yticklabels=["Benign", "Malware"],
               xlabel="Dự đoán", ylabel="Thực tế",
               title=f"{label}\nthr={m['threshold']} | FPR={m['fpr']*100:.2f}%")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{cm[r, c]:,}", ha="center", va="center",
                        color="white" if cm[r, c] > cm.max() / 2 else "black", fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    print(f"\nĐã xuất kết quả vào {OUT_DIR}/: model_comparison.csv, *_error_analysis.csv, roc_pr_curves.png, confusion_matrices.png")


if __name__ == "__main__":
    main()