# split_data.py - Chia dữ liệu BODMAS cố định theo thời gian (temporal split)
# Mục tiêu: tổng 3 tập = 50,000 mẫu (35,000 train / 7,500 val / 7,500 test), không ngẫu nhiên.
# Chuẩn bị: đặt bodmas.npz và bodmas_metadata.csv trong thư mục data/ cạnh file này.
# Kết quả:  data/train_raw.npz, data/val_raw.npz, data/test_raw.npz

"""
Trích nguồn của dataset
@inproceedings{bodmas,
  title = {BODMAS: An Open Dataset for Learning based Temporal Analysis of PE Malware},
  author = {Yang, Limin and Ciptadi, Arridhana and Laziuk, Ihar and Ahmadzadeh, Ali and Wang, Gang},
  booktitle = {4th Deep Learning and Security Workshop},
  year = {2021}
}
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# ================= CẤU HÌNH =================
DATA_DIR = Path(__file__).parent / "data"
TRAIN_MONTHS = [
    "2019-09", "2019-10", "2019-11", "2019-12",
    "2020-01", "2020-02", "2020-03", "2020-04", "2020-05",
]
VAL_MONTHS = ["2020-06", "2020-07"]
TEST_MONTHS = ["2020-08", "2020-09"]

TOTAL_SAMPLES = 50000
N_VAL = 7500
N_TEST = 7500
MIN_BENIGN_WARN = 2000  # tối thiểu 2,000 benign để FPR 0.5% cho >= 10 FP thật
# ============================================


def row_hash(row):
    return hashlib.md5(np.ascontiguousarray(row, dtype=np.float32).tobytes()).digest()


def build_split(month_str, timestamps, months):
    """Lấy toàn bộ chỉ số thuộc các tháng chỉ định, sắp cố định theo thời gian."""
    for m in months:
        if not (month_str == m).any():
            raise ValueError(f"Tháng {m} không có dữ liệu!")
    idx = np.where(np.isin(month_str, months))[0]
    return idx[np.argsort(timestamps[idx], kind="stable")]


def drop_duplicates(X, idx, seen_hashes):
    """Loại các mẫu có vector đặc trưng trùng với các tập trước đó."""
    return np.array([i for i in idx if row_hash(X[i]) not in seen_hashes], dtype=int)


def take_fixed(idx, k):
    """Lấy đúng k mẫu trải đều theo thứ tự thời gian cố định (không ngẫu nhiên)."""
    if k >= len(idx):
        return idx
    pos = np.linspace(0, len(idx) - 1, k, dtype=int)
    return idx[pos]


def main():
    # 1. Tải dữ liệu từ data/ và kiểm tra khớp metadata
    with np.load(DATA_DIR / "bodmas.npz") as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(int)

    meta = pd.read_csv(DATA_DIR / "bodmas_metadata.csv")
    timestamps = pd.to_datetime(meta["timestamp"], format="mixed", utc=True).values
    assert len(timestamps) == len(y), "Metadata không khớp bodmas.npz!"
    month_str = pd.DatetimeIndex(timestamps).strftime("%Y-%m").values

    # 2. Gom theo tháng (sắp cố định theo thời gian) và lọc trùng chéo tập
    train_idx = build_split(month_str, timestamps, TRAIN_MONTHS)
    val_idx = build_split(month_str, timestamps, VAL_MONTHS)
    test_idx = build_split(month_str, timestamps, TEST_MONTHS)

    h_tr = {row_hash(X[i]) for i in train_idx}
    val_before, test_before = len(val_idx), len(test_idx)
    val_idx = drop_duplicates(X, val_idx, h_tr)
    h_tr_va = h_tr | {row_hash(X[i]) for i in val_idx}
    test_idx = drop_duplicates(X, test_idx, h_tr_va)
    print(f"Đã lọc mẫu trùng vector: val bỏ {val_before - len(val_idx)}, test bỏ {test_before - len(test_idx)}")

    # 3. Rút gọn cố định: ưu tiên đủ N_VAL / N_TEST, phần còn lại dồn cho train (tổng <= TOTAL_SAMPLES)
    total_avail = len(train_idx) + len(val_idx) + len(test_idx)
    if total_avail > TOTAL_SAMPLES:
        n_va = min(N_VAL, len(val_idx))
        n_te = min(N_TEST, len(test_idx))
        n_tr = min(TOTAL_SAMPLES - n_va - n_te, len(train_idx))
        train_idx = take_fixed(train_idx, n_tr)
        val_idx = take_fixed(val_idx, n_va)
        test_idx = take_fixed(test_idx, n_te)

    # 4. Kiểm tra ranh giới thời gian, số mẫu benign/malware & phân bố theo tháng
    print("\n=== KIỂM TRA CÁC TẬP ===")
    for name, idx in [("Train", train_idx), ("Val  ", val_idx), ("Test ", test_idx)]:
        n_benign = int((y[idx] == 0).sum())
        n_mal = int((y[idx] == 1).sum())
        print(
            f"{name}: {timestamps[idx].min()} -> {timestamps[idx].max()} "
            f"| n={len(idx):6d} (benign={n_benign:5d}, malware={n_mal:5d}, ratio={y[idx].mean():.3f})"
        )
        if name.strip() in ("Val", "Test") and n_benign < MIN_BENIGN_WARN:
            print(f"  [CẢNH BÁO] {name.strip()} chỉ có {n_benign} mẫu benign (< {MIN_BENIGN_WARN}), FPR 0.5% có thể cho ít hơn 10 FP.")
    print(f"Tổng 3 tập: {len(train_idx) + len(val_idx) + len(test_idx):,} mẫu")

    assert timestamps[train_idx].max() < timestamps[val_idx].min(), "Rò rỉ thời gian train -> val!"
    assert timestamps[val_idx].max() < timestamps[test_idx].min(), "Rò rỉ thời gian val -> test!"
    assert not (set(train_idx) & set(val_idx))
    assert not (set(train_idx) & set(test_idx))
    assert not (set(val_idx) & set(test_idx))

    print("\n=== TỶ LỆ MÃ ĐỘC THEO THÁNG ===")
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    for m in TRAIN_MONTHS + VAL_MONTHS + TEST_MONTHS:
        m_idx = all_idx[month_str[all_idx] == m]
        print(f"  {m}: n={len(m_idx):5d} | malware ratio={y[m_idx].mean():.3f}")

    # 5. Lưu 3 file vào data/ kèm orig_idx để tra ngược metadata trong evaluate.py
    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        month_int = np.array([int(m.replace("-", "")) for m in month_str[idx]], dtype=np.int32)
        np.savez(
            DATA_DIR / f"{name}_raw.npz",
            X=X[idx],
            y=y[idx],
            month=month_int,
            orig_idx=idx,
        )

    print(f"\nĐã chia và lưu xong vào {DATA_DIR}/: train_raw.npz, val_raw.npz, test_raw.npz")


if __name__ == "__main__":
    main()