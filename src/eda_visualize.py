"""단계 2 EDA(1): 불량 패턴별 예시 시각화 + 클래스 분포 + 라벨 부분 캐싱."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 화면 없이 파일로 저장
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

RAW = r"C:\Users\ksc42\Documents\wafer-project\data\raw\LSWMD.pkl"
PROC = r"C:\Users\ksc42\Documents\wafer-project\data\processed"
FIG = r"C:\Users\ksc42\Documents\wafer-project\reports\figures"
os.makedirs(PROC, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# 0=웨이퍼 바깥, 1=정상 다이, 2=불량 다이
CMAP = ListedColormap(["#f2f2f2", "#5b8def", "#e03131"])

DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring",
           "Loc", "Near-full", "Random", "Scratch"]


def flatten(x):
    """failureType 셀을 문자열로. 빈 배열(미분류)은 'none'으로."""
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return "none"
        return str(x.ravel()[0])
    return "none" if x is None or x == "" else str(x)


print("[1] 원본 로딩...")
df = pd.read_pickle(RAW)
df["label"] = df["failureType"].apply(flatten)

# [2] 라벨된 불량 데이터만 캐싱 (none 제외)
labeled = df[df["label"].isin(DEFECTS)][["waferMap", "label", "dieSize", "lotName"]].reset_index(drop=True)
out = os.path.join(PROC, "labeled_wafers.pkl")
labeled.to_pickle(out)
print(f"[2] 라벨된 불량 {len(labeled):,}장 저장 -> {out}")

# [3] 패턴별 예시 1장씩 그리드
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, name in zip(axes.ravel(), DEFECTS):
    sample = labeled[labeled["label"] == name].iloc[0]["waferMap"]
    ax.imshow(sample, cmap=CMAP, vmin=0, vmax=2)
    ax.set_title(f"{name}\n{sample.shape}", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("WM-811K: One Example per Defect Pattern", fontsize=15, y=0.98)
# 범례
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ["#f2f2f2", "#5b8def", "#e03131"]]
fig.legend(handles, ["0: outside wafer", "1: normal die", "2: defective die"],
           loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.tight_layout(rect=[0, 0.04, 1, 0.96])
p1 = os.path.join(FIG, "01_sample_per_class.png")
fig.savefig(p1, dpi=120); plt.close(fig)
print(f"[3] 저장: {p1}")

# [4] 클래스 분포 막대그래프 (불량 8종)
counts = labeled["label"].value_counts().reindex(DEFECTS)
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(counts.index, counts.values, color="#5b8def")
ax.bar_label(bars, fmt="%d", padding=3, fontsize=9)
ax.set_title("Defect Class Distribution (labeled defects only, n=%d)" % len(labeled))
ax.set_ylabel("number of wafers")
ax.set_yscale("log")  # 불균형이 심해 로그 스케일
ax.set_ylabel("number of wafers (log scale)")
plt.xticks(rotation=20)
fig.tight_layout()
p2 = os.path.join(FIG, "02_class_distribution.png")
fig.savefig(p2, dpi=120); plt.close(fig)
print(f"[4] 저장: {p2}")
print("완료.")
