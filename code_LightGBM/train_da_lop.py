# train_lgbm_multiclass.py - LightGBM tự cài đặt (PyTorch + EFB), PHÂN LOẠI ĐA LỚP
# Mỗi vòng boosting xây K cây (mỗi lớp 1 cây), xác suất = softmax(điểm K lớp).
# Nhãn dự đoán = argmax xác suất (không dùng ngưỡng).
# v1.2: thêm trọng số lớp (class weight) vào gradient/hessian để lớp hiếm được học,
#       early stopping theo macro-F1 trên val thay vì val_loss.
# Đầu vào: data/train_time.npz, val_time.npz, test_time.npz  (khóa: X, y, class_names)
# Đầu ra:  models/lgbm_mc_model.joblib, models/lgbm_mc_schema.json, reports/lgbm_mc_test_preds.npz

import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as Fn
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# ================= CẤU HÌNH =================
try:
    HERE = Path(__file__).parent
except NameError:  # chạy trong notebook Colab -> mount Drive trước
    from google.colab import drive
    drive.mount("/content/drive")
    HERE = Path("/content/drive/MyDrive")
DATA_DIR = HERE / "BODMAS_Project"
MODEL_DIR = HERE / "BODMAS_Project/models"
REPORT_DIR = HERE / "BODMAS_Project/reports"

SEED = 42
VERSION = "lgbm-mc-1.2"
N_BINS = 255
MAX_BUNDLE_BINS = 255
PARAMS = {"num_leaves": 31, "lr": 0.1, "lam": 1.0, "min_data": 5}   # min_data nhỏ để lớp hiếm tách được
N_ROUNDS = 300          # mỗi vòng = K cây, nên tổng số cây = vòng x K
PATIENCE = 50           # macro-F1 dao động nhiều hơn loss nên để patience lớn hơn
ALPHA = 1.0             # độ mạnh cân bằng lớp: 0 = tắt, 1 = cân bằng hoàn toàn (trọng số ~ 1/số mẫu lớp), >1 = phạt thêm lớp hiếm
# ============================================

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_npz(path):
    with np.load(path, allow_pickle=True) as d:
        X = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y = d["y"].astype(int)
        names = [str(s) for s in d["class_names"]] if "class_names" in d else None
    return X, y, names


# ================== 1. Chia bin ==================
def make_thresholds(X, n_bins):
    n, d = X.shape
    col = X.sort(dim=0).values
    idx = torch.tensor([(n * i) // n_bins for i in range(1, n_bins)], device=X.device)
    t = col[idx]
    valid = torch.ones_like(t, dtype=torch.bool)
    valid[1:] = t[1:] > t[:-1]
    return [t[valid[:, f], f].contiguous() for f in range(d)]


def binning(X, thr_list):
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


# ================== 5. Huấn luyện đa lớp (softmax, K cây / vòng) ==================
def class_weights(y, K, alpha):
    """Trọng số mỗi lớp ~ (tổng / (K * số mẫu lớp)) ** alpha, chuẩn hóa để trung bình theo mẫu = 1."""
    cnt = torch.bincount(y, minlength=K).float().clamp(min=1)
    w = (cnt.sum() / (K * cnt)) ** alpha
    return w / w[y].mean()


def val_step(Fv, yv, cw=None):
    loss = Fn.cross_entropy(Fv, yv).item()                       # loss thường (không trọng số)
    loss_bal = Fn.cross_entropy(Fv, yv, weight=cw).item() if cw is not None else loss
    pred = Fv.argmax(dim=1)
    acc = (pred == yv).float().mean().item()
    mf1 = f1_score(yv.cpu().numpy(), pred.cpu().numpy(), average="macro", zero_division=0)
    return loss, loss_bal, acc, mf1


def train(Xb, y, Xvb, yv, K, d, nb, p, n_rounds=100, patience=5, alpha=0.0):
    n = Xb.shape[0]
    Y = Fn.one_hot(y, K).float()

    # Trọng số lớp -> mỗi mẫu 1 trọng số, nhân vào gradient & hessian
    cw = class_weights(y, K, alpha)
    W = cw[y][:, None]                                 # (n, 1)
    w_cls = [round(cw[k].item(), 2) for k in range(K)]
    print("Trọng số từng lớp (nhãn 0..K-1):", w_cls)

    # Điểm khởi tạo mỗi lớp = log(tần suất lớp CÓ TRỌNG SỐ), để điểm xuất phát khớp với hàm mục tiêu
    # (alpha=1 -> các lớp gần như ngang nhau; alpha=0 -> đúng tần suất thật)
    prior = ((Y * W).sum(dim=0) / W.sum()).clamp(min=1e-6)
    init_score = torch.log(prior)                      # (K,)

    F = init_score.expand(n, K).clone()
    Fv = init_score.expand(Xvb.shape[0], K).clone()
    factor = K / (K - 1.0)                             # hệ số hessian như LightGBM

    rounds = []                                        # mỗi phần tử = list K cây
    best_mf1, best_loss, best_round = -1.0, 1e9, 0

    for r in range(n_rounds):
        P = torch.softmax(F, dim=1)
        G = (P - Y) * W                                # gradient cross-entropy có trọng số (n, K)
        H = (factor * P * (1 - P)).clamp(min=1e-6) * W # hessian có trọng số (n, K)

        round_trees = []
        for k in range(K):                             # mỗi lớp 1 cây
            tree, row_val = build_tree(
                Xb, G[:, k].contiguous(), H[:, k].contiguous(), d, nb, p
            )
            round_trees.append(tree)
            F[:, k] += row_val
            Fv[:, k] += predict_tree(tree, Xvb)
        rounds.append(round_trees)

        loss_plain, loss, acc, mf1 = val_step(Fv, yv, cw)
        print(f"Vòng {r + 1} ({K} cây): val_loss={loss_plain:.4f}  val_loss_cânbằng={loss:.4f}  "
              f"val_acc={acc:.4f}  val_macroF1={mf1:.4f}")
        # Early stopping theo macro-F1; F1 xấp xỉ nhau (sai số 1e-3) thì xét val_loss cân bằng lớp để phá thế hòa
        improved = (mf1 > best_mf1 + 1e-3) or (abs(mf1 - best_mf1) <= 1e-3 and loss < best_loss)
        if improved:
            best_mf1, best_loss, best_round = max(mf1, best_mf1), loss, r
        elif r - best_round >= patience:
            print(f"Dừng sớm, vòng tốt nhất: {best_round + 1} (val_macroF1={best_mf1:.4f})")
            break
    return rounds[: best_round + 1], init_score


def predict_scores(rounds, init_score, Xb):
    """Điểm thô (n, K) = init_score + tổng điểm các cây của từng lớp."""
    score = init_score.to(Xb.device).expand(Xb.shape[0], -1).clone()
    for round_trees in rounds:
        for k, tree in enumerate(round_trees):
            score[:, k] += predict_tree(tree, Xb)
    return score


def predict_proba(rounds, init_score, Xb):
    return torch.softmax(predict_scores(rounds, init_score, Xb), dim=1)


def predict_new(model, X):
    """Dự đoán dữ liệu thô mới (dùng trong app.py).
    Trả về: nhãn (argmax), xác suất (n, K)."""
    X_np = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_t = torch.as_tensor(X_np, dtype=torch.float32, device=dev)
    thr = [t.to(dev) for t in model["thresholds"]]
    with torch.no_grad():
        Xb = binning(X_t, thr)
        Xb = efb_transform(Xb, model["bundles"], model["default"])
        rounds = [
            [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in t.items()} for t in rt]
            for rt in model["rounds"]
        ]
        prob = predict_proba(rounds, model["init_score"], Xb).cpu().numpy()
    labels = prob.argmax(axis=1)
    return labels, prob


# ================== 6. Chạy huấn luyện, đánh giá & lưu ==================
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    assert DATA_DIR.exists(), (
        f"Không thấy thư mục dữ liệu: {DATA_DIR}\n"
        "Kiểm tra Drive đã mount chưa và đường dẫn BODMAS_Project/data có đúng không."
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    print("Thiết bị:", dev)

    X_tr_np, y_tr_np, names = load_npz(DATA_DIR / "train_raw.npz")
    X_va_np, y_va_np, _ = load_npz(DATA_DIR / "val_raw.npz")
    X_te_np, y_te_np, _ = load_npz(DATA_DIR / "test_raw.npz")

    K = len(names) if names else int(max(y_tr_np.max(), y_va_np.max(), y_te_np.max())) + 1
    names = names or [str(i) for i in range(K)]
    assert set(np.unique(y_tr_np)) == set(range(K)), "Train phải có đủ K lớp (nhãn 0..K-1)"
    print(f"Số lớp K = {K}: {names}")

    # Đếm mẫu từng lớp ở 3 tập (để kiểm tra lệch phân phối theo thời gian)
    print(f"\n{'Lớp':<20}{'train':>8}{'val':>8}{'test':>8}")
    for k in range(K):
        print(f"{names[k]:<20}{(y_tr_np == k).sum():>8}{(y_va_np == k).sum():>8}{(y_te_np == k).sum():>8}")
    print()

    X_train = torch.tensor(X_tr_np, dtype=torch.float32, device=dev)
    y_train = torch.tensor(y_tr_np, dtype=torch.long, device=dev)
    X_val = torch.tensor(X_va_np, dtype=torch.float32, device=dev)
    y_val = torch.tensor(y_va_np, dtype=torch.long, device=dev)
    X_test = torch.tensor(X_te_np, dtype=torch.float32, device=dev)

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

    rounds, init_score = train(
        Xb_train, y_train, Xb_val, y_val, K, d_feat, nb, PARAMS,
        n_rounds=N_ROUNDS, patience=PATIENCE, alpha=ALPHA,
    )

    with torch.no_grad():
        P_va = predict_proba(rounds, init_score, Xb_val).cpu().numpy().astype(np.float32)
        P_te = predict_proba(rounds, init_score, Xb_test).cpu().numpy().astype(np.float32)

    print(f"Số vòng giữ lại: {len(rounds)} (= {len(rounds) * K} cây)")

    # Đánh giá
    pred_va = P_va.argmax(axis=1)
    pred_te = P_te.argmax(axis=1)
    print(f"\nVAL : acc={(pred_va == y_va_np).mean():.4f} | "
          f"macro-F1={f1_score(y_va_np, pred_va, average='macro', zero_division=0):.4f}")
    print(f"TEST: acc={(pred_te == y_te_np).mean():.4f} | "
          f"macro-F1={f1_score(y_te_np, pred_te, average='macro', zero_division=0):.4f}")
    print("\n=== TEST: báo cáo từng lớp ===")
    print(classification_report(y_te_np, pred_te, labels=list(range(K)),
                                target_names=names, digits=4, zero_division=0))
    print("Ma trận nhầm lẫn (hàng = thật, cột = dự đoán):")
    print(confusion_matrix(y_te_np, pred_te, labels=list(range(K))))

    # Lưu model
    def to_cpu(t):
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in t.items()}

    model_bundle = {
        "rounds": [[to_cpu(t) for t in rt] for rt in rounds],
        "init_score": init_score.cpu(),
        "thresholds": [t.cpu() for t in thresholds],   # ngưỡng chia bin (khác ngưỡng quyết định)
        "bundles": bundles,
        "default": default,
        "class_names": names,
        "n_classes": K,
        "version": VERSION,
        "params": PARAMS,
        "alpha": ALPHA,
    }
    joblib.dump(model_bundle, MODEL_DIR / "lgbm_mc_model.joblib", compress=3)

    schema = {
        "model_version": VERSION,
        "n_classes": K,
        "class_names": names,
        "n_features_raw": int(X_tr_np.shape[1]),
        "n_bundles": len(bundles),
        "n_rounds": len(rounds),
        "trees_per_round": K,
        "n_bins": N_BINS,
        "max_bundle_bins": MAX_BUNDLE_BINS,
        "class_weight_alpha": ALPHA,
        "early_stopping": "val macro-F1",
        "preprocessing": ["nan_to_num(float32)", "quantile_binning(fit on train)", "EFB(fit on train)"],
        "decision_rule": "argmax(softmax)",
    }
    (MODEL_DIR / "lgbm_mc_schema.json").write_text(
        json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    np.savez(
        REPORT_DIR / "lgbm_mc_test_preds.npz",
        y_true=y_te_np,
        y_prob=P_te,
        y_pred=pred_te,
        y_val_true=y_va_np,
        y_val_prob=P_va,
        class_names=np.array(names),
    )
    print("\nHoàn tất: models/lgbm_mc_model.joblib, models/lgbm_mc_schema.json, "
          "reports/lgbm_mc_test_preds.npz")


if __name__ == "__main__":
    main()
