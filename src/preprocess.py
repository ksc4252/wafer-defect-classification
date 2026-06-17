"""단계 3 전처리: 가변 크기 웨이퍼맵 -> 64x64 통일 -> train/val/test 분리 -> 저장.

- 입력: data/processed/labeled_wafers.pkl (라벨된 불량 25,519장)
- 출력: data/processed/wafer_dataset.npz  (X/y train·val·test + 클래스명)
        reports/figures/03_resize_example.png (전처리 전/후 비교)
"""
import os
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

PROC = r"C:\Users\ksc42\Documents\wafer-project\data\processed"
FIG = r"C:\Users\ksc42\Documents\wafer-project\reports\figures"
IMG = 64  # 통일할 크기 (IMG x IMG)
CMAP = ListedColormap(["#f2f2f2", "#5b8def", "#e03131"])

# 1) 캐시된 라벨 데이터 로드
df = pd.read_pickle(os.path.join(PROC, "labeled_wafers.pkl"))
print(f"[1] 로드: {len(df):,}장")

# 2) 라벨 문자열 -> 정수 인코딩 (알파벳 순 고정)
classes = sorted(df["label"].unique())              # 8개 불량 클래스
class_to_idx = {c: i for i, c in enumerate(classes)}
y = df["label"].map(class_to_idx).to_numpy(dtype=np.int64)
print(f"[2] 클래스 {len(classes)}종: {classes}")

# 3) 각 웨이퍼맵을 64x64로 resize (nearest: 0/1/2 값 보존)
def resize_map(m):
    return cv2.resize(m.astype(np.uint8), (IMG, IMG), interpolation=cv2.INTER_NEAREST)

X = np.stack([resize_map(m) for m in df["waferMap"]]).astype(np.uint8)  # (N, 64, 64)
print(f"[3] 크기 통일 완료: X shape = {X.shape}, 값 종류 = {np.unique(X)}")

# 4) 분리: train 70% / val 15% / test 15% (클래스 비율 유지)
X_tr, X_tmp, y_tr, y_tmp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42)
X_val, X_te, y_val, y_te = train_test_split(
    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)
print(f"[4] 분리: train {len(y_tr):,} / val {len(y_val):,} / test {len(y_te):,}")

# 분리 후에도 클래스 비율이 유지되는지 확인
def dist(y_):
    c = np.bincount(y_, minlength=len(classes))
    return "  ".join(f"{classes[i]}:{c[i]}" for i in range(len(classes)))
print("    train:", dist(y_tr))
print("    val  :", dist(y_val))
print("    test :", dist(y_te))

# 5) 저장 (한 파일로)
out = os.path.join(PROC, "wafer_dataset.npz")
np.savez_compressed(out, X_train=X_tr, y_train=y_tr,
                    X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
                    classes=np.array(classes))
print(f"[5] 저장: {out}  ({os.path.getsize(out)/1e6:.1f} MB)")

# 6) 전처리 전/후 비교 그림 (원본 크기 vs 64x64)
fig, axes = plt.subplots(2, 3, figsize=(10, 7))
picks = [df[df["label"] == c].index[0] for c in ["Center", "Edge-Ring", "Scratch"]]
for col, idx in enumerate(picks):
    orig = df.loc[idx, "waferMap"]
    lab = df.loc[idx, "label"]
    axes[0, col].imshow(orig, cmap=CMAP, vmin=0, vmax=2)
    axes[0, col].set_title(f"{lab}\noriginal {orig.shape}")
    axes[1, col].imshow(resize_map(orig), cmap=CMAP, vmin=0, vmax=2)
    axes[1, col].set_title(f"resized ({IMG}x{IMG})")
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Preprocessing: variable size -> fixed 64x64", fontsize=14)
fig.tight_layout()
p = os.path.join(FIG, "03_resize_example.png")
fig.savefig(p, dpi=120); plt.close(fig)
print(f"[6] 저장: {p}")
print("완료.")
