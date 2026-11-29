# train_lgbm.py - Huấn luyện LightGBM tự cài đặt (PyTorch + EFB) trên BODMAS
# Đầu vào: data/train_raw.npz, data/val_raw.npz, data/test_raw.npz (từ split_data.py)
# Đầu ra:  models/lgbm_model.joblib, models/lgbm_feature_schema.json, reports/lgbm_test_preds.npz

import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as Fn
from sklearn.metrics import roc_curve

# ================= CẤU HÌNH =================
HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
MODEL_DIR = HERE / "models"
REPORT_DIR = HERE / "reports"

SEED = 42
VERSION = "lgbm-1.1"
N_BINS = 255            # số bin tối đa cho mỗi đặc trưng
MAX_BUNDLE_BINS = 255   # số bin tối đa cho mỗi bundle EFB
TARGET_FPR = 0.001     # FPR mục tiêu <= 0.5% (thống nhất với LogReg và RF)
PARAMS = {"num_leaves": 31, "lr": 0.1, "lam": 1.0, "min_data": 20}
N_ROUNDS = 500
PATIENCE = 20
# ============================================

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_npz(path):
    with np.load(path) as d:
        X = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y = d["y"].astype(int)
        orig_idx = d["orig_idx"].astype(int) if "orig_idx" in d else np.arange(len(y))
    return X, y, orig_idx


# ================== 1. Chia bin ==================
def make_thresholds(X, n_bins):
    """Ngưỡng theo phân vị cho từng đặc trưng (đã loại ngưỡng trùng)."""
    n, d = X.shape
    col = X.sort(dim=0).values
    idx = torch.tensor([(n * i) // n_bins for i in range(1, n_bins)], device=X.device)
    t = col[idx]
    valid = torch.ones_like(t, dtype=torch.bool)
    valid[1:] = t[1:] > t[:-1]
    return [t[valid[:, f], f].contiguous() for f in range(d)]


def binning(X, thr_list):
    """bin = số ngưỡng nhỏ hơn x."""
    cols = [
        torch.searchsorted(thr_list[f], X[:, f].contiguous(), right=False)
        for f in range(X.shape[1])
    ]
    return torch.stack(cols, dim=1)


# ================== 2. EFB: gộp đặc trưng thưa ==================
def efb_fit(Xb, thr_list, max_bundle_bins):
    A = Xb.cpu().numpy()
    n, d = A.shape
    default, nz = [], []
    for f in range(d):
        dv = int(np.bincount(A[:, f]).argmax())
        default.append(dv)
        nz.append(A[:, f] != dv)

    order = sorted(range(d), key=lambda f: -int(nz[f].sum()))
    bundles = []
    for f in order:
        need = len(thr_list[f])
        sparse = nz[f].sum() < 0.5 * n
        placed = False
        if sparse:
            for b in bundles:
                if (
                    b["sparse"]
                    and b["size"] + need <= max_bundle_bins - 1
                    and not (nz[f] & b["rows"]).any()
                ):
                    b["members"].append((f, b["size"]))
                    b["rows"] |= nz[f]
                    b["size"] += need
                    placed = True
                    break
        if not placed:
            bundles.append({
                "members": [(f, 0)],
                "rows": nz[f].copy(),
                "size": need,
                "sparse": bool(sparse),
            })
    print(f"EFB: {d} đặc trưng -> {len(bundles)} bundle")
    return [b["members"] for b in bundles], default


def efb_transform(Xb, bundles, default):
    n = Xb.shape[0]
    out = torch.zeros(n, len(bundles), dtype=torch.long, device=Xb.device)
    for j, members in enumerate(bundles):
        if len(members) == 1:
            out[:, j] = Xb[:, members[0][0]]
        else:
            v = torch.zeros(n, dtype=torch.long, device=Xb.device)
            for f, off in members:
                b = Xb[:, f]
                dv = default[f]
                val = off + (b - (b > dv).long()) + 1
                v = torch.where(b != dv, val, v)
            out[:, j] = v
    return out


# ================== 3. Histogram & tìm điểm tách ==================
def build_hist(rows, Xb, g, h, d, nb):
    m = rows.numel()
    offs = torch.arange(d, device=Xb.device) * nb
    idx = (Xb[rows] + offs).reshape(-1)
    gi = g[rows][:, None].expand(m, d).reshape(-1)
    hi = h[rows][:, None].expand(m, d).reshape(-1)
    src = torch.stack([gi, hi, torch.ones_like(gi)])
    hist = torch.zeros(3, d * nb, device=Xb.device, dtype=g.dtype)
    hist.index_add_(1, idx, src)
    return hist.view(3, d, nb)


def find_best_split(hist, G, H, cnt, p):
    lam, min_data = p["lam"], p["min_data"]
    parent = G * G / (H + lam)
    cum = hist.cumsum(dim=2)[:, :, :-1]
    gl, hl, cl = cum[0], cum[1], cum[2]
    gr, hr, cr = G - gl, H - hl, cnt - cl
    gain = gl * gl / (hl + lam) + gr * gr / (hr + lam) - parent
    gain = torch.where((cl >= min_data) & (cr >= min_data), gain, torch.full_like(gain, float("-inf")))
    flat = gain.reshape(-1)
    k = flat.argmax()
    best_gain = flat[k]
    nbm1 = gain.shape[1]
    out = torch.stack([best_gain, (k // nbm1).float(), (k % nbm1).float()]).tolist()
    if out[0] <= 0.0:
        return 0.0, None, None
    return out[0], int(out[1]), int(out[2])


# ================== 4. Xây & duyệt cây leaf-wise ==================
def make_leaf(rows, hist, nid, p):
    G = hist[0, 0].sum()
    H = hist[1, 0].sum()
    gain, f, b = find_best_split(hist, G, H, rows.numel(), p)
    Gf, Hf = G.item(), H.item()
    return {
        "rows": rows,
        "hist": hist,
        "G": Gf,
        "H": Hf,
        "id": nid,
        "value": -Gf / (Hf + p["lam"]) * p["lr"],
        "gain": gain,
        "feat": f,
        "bin": b,
    }


def build_tree(Xb, g, h, d, nb, p):
    n = Xb.shape[0]
    rows = torch.arange(n, device=Xb.device)
    hist = build_hist(rows, Xb, g, h, d, nb)

    N_feat, N_bin, N_left, N_right, N_val = [-1], [0], [-1], [-1], [0.0]
    root = make_leaf(rows, hist, 0, p)
    N_val[0] = root["value"]
    leaves = [root]

    while len(leaves) < p["num_leaves"]:
        best = None
        for lf in leaves:
            if lf["feat"] is not None and (best is None or lf["gain"] > best["gain"]):
                best = lf
        if best is None:
            break

        f, b = best["feat"], best["bin"]
        r = best["rows"]
        mask = Xb[r, f] <= b
        lrows, rrows = r[mask], r[~mask]

        if lrows.numel() <= rrows.numel():
            lh = build_hist(lrows, Xb, g, h, d, nb)
            rh = best["hist"] - lh
        else:
            rh = build_hist(rrows, Xb, g, h, d, nb)
            lh = best["hist"] - rh

        lid, rid = len(N_feat), len(N_feat) + 1
        for _ in range(2):
            N_feat.append(-1)
            N_bin.append(0)
            N_left.append(-1)
            N_right.append(-1)
            N_val.append(0.0)
        left = make_leaf(lrows, lh, lid, p)
        right = make_leaf(rrows, rh, rid, p)
        N_val[lid], N_val[rid] = left["value"], right["value"]
        pid = best["id"]
        N_feat[pid], N_bin[pid], N_left[pid], N_right[pid] = f, b, lid, rid

        best["rows"] = None
        best["hist"] = None
        leaves.remove(best)
        leaves += [left, right]

    row_val = torch.zeros(n, device=Xb.device, dtype=g.dtype)
    for lf in leaves:
        row_val[lf["rows"]] = lf["value"]

    tree = {
        "feat": torch.tensor(N_feat, dtype=torch.long, device=Xb.device),
        "bin": torch.tensor(N_bin, dtype=torch.long, device=Xb.device),
        "left": torch.tensor(N_left, dtype=torch.long, device=Xb.device),
        "right": torch.tensor(N_right, dtype=torch.long, device=Xb.device),
        "value": torch.tensor(N_val, dtype=torch.float32, device=Xb.device),
        "n_nodes": len(N_feat),
    }
    return tree, row_val


def predict_tree(tree, Xb):
    """Duyệt cây cho toàn bộ mẫu cùng lúc."""
    n = Xb.shape[0]
    ar = torch.arange(n, device=Xb.device)
    idx = torch.zeros(n, dtype=torch.long, device=Xb.device)
    for _ in range(tree["n_nodes"]):
        left = tree["left"][idx]
        is_leaf = left < 0
        if bool(is_leaf.all()):
            break
        f = tree["feat"][idx].clamp(min=0)
        go_left = Xb[ar, f] <= tree["bin"][idx]
        nxt = torch.where(go_left, left, tree["right"][idx])
        idx = torch.where(is_leaf, idx, nxt)
    return tree["value"][idx]


# ================== 5. Huấn luyện & chọn ngưỡng ==================
def val_step(Fv, yv):
    loss = Fn.binary_cross_entropy_with_logits(Fv, yv.float()).item()
    probs = torch.sigmoid(Fv)
    acc = ((probs >= 0.5).long() == yv).float().mean().item()
    return loss, acc


def train(Xb, y, Xvb, yv, d, nb, p, n_rounds=100, patience=5):
    n = Xb.shape[0]
    yf = y.float()

    pos = yf.mean().clamp(1e-6, 1 - 1e-6)
    init_score = torch.log(pos / (1 - pos)).item()

    F = torch.full((n,), init_score, device=Xb.device)
    Fv = torch.full((Xvb.shape[0],), init_score, device=Xb.device)

    trees = []
    best_loss, best_round = 1e9, 0

    for r in range(n_rounds):
        prob = torch.sigmoid(F)
        g = prob - yf
        h = (prob * (1 - prob)).clamp(min=1e-6)

        tree, row_val = build_tree(Xb, g.contiguous(), h.contiguous(), d, nb, p)
        trees.append(tree)
        F += row_val
        Fv += predict_tree(tree, Xvb)

        loss, acc = val_step(Fv, yv)
        print(f"Vòng {r + 1}: val_loss={loss:.4f}  val_acc={acc:.4f}")
        if loss < best_loss:
            best_loss, best_round = loss, r
        elif r - best_round >= patience:
            print(f"Dừng sớm, vòng tốt nhất: {best_round + 1}")
            break
    return trees[: best_round + 1], init_score


def predict_proba(trees, init_score, Xb):
    """Xác suất lớp 1 = sigmoid(init_score + tổng điểm các cây)."""
    score = torch.full((Xb.shape[0],), init_score, device=Xb.device)
    for tree in trees:
        score += predict_tree(tree, Xb)
    return torch.sigmoid(score)


def pick_threshold(y_va, s_va, target_fpr):
    """Chọn ngưỡng hữu hạn thấp nhất trên val sao cho FPR <= target_fpr."""
    fpr, _, thr = roc_curve(y_va, s_va)
    valid = np.where((fpr <= target_fpr) & np.isfinite(thr))[0]
    return float(thr[valid[-1]]) if len(valid) > 0 else 1.0


def predict_new(model, X, threshold=None):
    """Dự đoán trên dữ liệu thô mới (numpy hoặc tensor) — dùng trực tiếp trong app.py."""
    X_np = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_t = torch.as_tensor(X_np, dtype=torch.float32, device=dev)
    thr = [t.to(dev) for t in model["thresholds"]]
    with torch.no_grad():
        Xb = binning(X_t, thr)
        Xb = efb_transform(Xb, model["bundles"], model["default"])
        trees = [
            {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in t.items()}
            for t in model["trees"]
        ]
        prob = predict_proba(trees, model["init_score"], Xb).cpu().numpy()
    use_thr = model["threshold"] if threshold is None else float(threshold)
    labels = (prob >= use_thr).astype(int)
    return labels, prob


# ================== 6. Chạy huấn luyện & lưu 3 file chuẩn ==================
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    print("Thiết bị:", dev)

    X_tr_np, y_tr_np, _ = load_npz(DATA_DIR / "train_raw.npz")
    X_va_np, y_va_np, _ = load_npz(DATA_DIR / "val_raw.npz")
    X_te_np, y_te_np, orig_te = load_npz(DATA_DIR / "test_raw.npz")

    X_train = torch.tensor(X_tr_np, dtype=torch.float32, device=dev)
    y_train = torch.tensor(y_tr_np, dtype=torch.long, device=dev)
    X_val = torch.tensor(X_va_np, dtype=torch.float32, device=dev)
    y_val = torch.tensor(y_va_np, dtype=torch.long, device=dev)
    X_test = torch.tensor(X_te_np, dtype=torch.float32, device=dev)

    classes, y_tr = torch.unique(y_train, sorted=True, return_inverse=True)
    y_va = torch.searchsorted(classes, y_val)
    assert len(classes) == 2, "Bài toán nhị phân cần đúng 2 lớp"

    # Chia bin và gộp EFB (chỉ học trên train)
    thresholds = make_thresholds(X_train, N_BINS)
    Xb_train = binning(X_train, thresholds)
    Xb_val = binning(X_val, thresholds)
    Xb_test = binning(X_test, thresholds)

    bundles, default = efb_fit(Xb_train, thresholds, MAX_BUNDLE_BINS)
    Xb_train = efb_transform(Xb_train, bundles, default)
    Xb_val = efb_transform(Xb_val, bundles, default)
    Xb_test = efb_transform(Xb_test, bundles, default)

    d_feat = len(bundles)
    nb = max(MAX_BUNDLE_BINS, N_BINS)

    # Huấn luyện với early stopping trên val
    trees, init_score = train(
        Xb_train, y_tr, Xb_val, y_va, d_feat, nb, PARAMS,
        n_rounds=N_ROUNDS, patience=PATIENCE,
    )

    # Chọn ngưỡng trên val sao cho FPR <= 0.5% và dự đoán trên test
    with torch.no_grad():
        s_va = predict_proba(trees, init_score, Xb_val).cpu().numpy().astype(np.float32)
        s_te = predict_proba(trees, init_score, Xb_test).cpu().numpy().astype(np.float32)

    threshold = pick_threshold(y_va_np, s_va, TARGET_FPR)
    print(f"Số cây giữ lại: {len(trees)} | ngưỡng (FPR <= {TARGET_FPR}): {threshold:.4f}")

    # Lưu 3 file chuẩn cho evaluate.py và app.py
    def to_cpu(t):
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in t.items()}

    model_bundle = {
        "trees": [to_cpu(t) for t in trees],
        "init_score": init_score,
        "thresholds": [t.cpu() for t in thresholds],
        "bundles": bundles,
        "default": default,
        "classes": classes.cpu(),
        "threshold": threshold,
        "version": VERSION,
        "params": PARAMS,
    }
    joblib.dump(model_bundle, MODEL_DIR / "lgbm_model.joblib", compress=3)

    schema = {
        "model_version": VERSION,
        "n_features_raw": int(X_tr_np.shape[1]),
        "n_bundles": len(bundles),
        "n_bins": N_BINS,
        "max_bundle_bins": MAX_BUNDLE_BINS,
        "preprocessing": ["nan_to_num(float32)", "quantile_binning(fit on train)", "EFB(fit on train)"],
        "threshold": threshold,
        "target_fpr": TARGET_FPR,
    }
    (MODEL_DIR / "lgbm_feature_schema.json").write_text(
        json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    np.savez(
        REPORT_DIR / "lgbm_test_preds.npz",
        y_true=y_te_np,
        y_score=s_te,
        y_val_true=y_va_np,
        y_val_score=s_va,
        threshold=np.array(threshold, dtype=np.float32),
        orig_idx=orig_te,
    )
    print("Hoàn tất: models/lgbm_model.joblib, models/lgbm_feature_schema.json, reports/lgbm_test_preds.npz")


if __name__ == "__main__":
    main()
