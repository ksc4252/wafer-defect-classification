"""단계 5: Grad-CAM — 모델이 웨이퍼의 어디를 보고 판단했는지 시각화.

- 입력: models/cnn_best.pt, data/processed/wafer_dataset.npz
- 출력: reports/figures/06_gradcam.png
  (클래스별로 [웨이퍼 원본] vs [회색 웨이퍼 + 주목 히트맵] 비교)
"""
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

sys.path.append(os.path.dirname(__file__))
from model import WaferCNN

PROC = r"C:\Users\ksc42\Documents\wafer-project\data\processed"
FIG = r"C:\Users\ksc42\Documents\wafer-project\reports\figures"
MODELS = r"C:\Users\ksc42\Documents\wafer-project\models"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CMAP = ListedColormap(["#f2f2f2", "#5b8def", "#e03131"])

# 모델 로드
ckpt = torch.load(os.path.join(MODELS, "cnn_best.pt"), map_location=DEVICE, weights_only=False)
classes = list(ckpt["classes"])
model = WaferCNN(len(classes)).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()

# 데이터(테스트셋) 로드
d = np.load(os.path.join(PROC, "wafer_dataset.npz"), allow_pickle=True)
Xte, yte = d["X_test"], d["y_test"]

# Grad-CAM: 마지막 합성곱 블록의 활성층을 대상으로
target_layers = [model.features[2][2]]  # block(64,128)의 ReLU (16x16)
cam = GradCAM(model=model, target_layers=target_layers)


def get_input(x_uint8):
    t = torch.from_numpy((x_uint8.astype(np.float32) / 2.0)[None, None])  # (1,1,64,64)
    return t.to(DEVICE)


# 각 클래스에서 "정확히 맞춘" 샘플 1장씩 선택
picks = {}
for c in range(len(classes)):
    idxs = np.where(yte == c)[0]
    chosen = idxs[0]
    for i in idxs:
        with torch.no_grad():
            pred = model(get_input(Xte[i])).argmax(1).item()
        if pred == c:
            chosen = i
            break
    picks[c] = chosen

# 그림: 8클래스 -> 4행 x 4열 (한 클래스당 [원본][히트맵] 2칸)
fig, axes = plt.subplots(4, 4, figsize=(13, 13))
for c in range(len(classes)):
    i = picks[c]
    wafer = Xte[i]
    inp = get_input(wafer)
    with torch.no_grad():
        pred = model(inp).argmax(1).item()
    grayscale_cam = cam(input_tensor=inp, targets=[ClassifierOutputTarget(c)])[0]  # (64,64)

    r, base = c // 2, (c % 2) * 2
    ax0, ax1 = axes[r, base], axes[r, base + 1]
    ax0.imshow(wafer, cmap=CMAP, vmin=0, vmax=2)
    ax0.set_title(f"{classes[c]}  (wafer)", fontsize=10)
    ax1.imshow(wafer, cmap="gray_r", vmin=0, vmax=2)        # 회색 웨이퍼
    ax1.imshow(grayscale_cam, cmap="jet", alpha=0.5)        # 주목 히트맵 겹침
    ok = "O" if pred == c else "X"
    ax1.set_title(f"Grad-CAM  pred:{classes[pred]} [{ok}]", fontsize=10)
    ax0.set_xticks([]); ax0.set_yticks([]); ax1.set_xticks([]); ax1.set_yticks([])

fig.suptitle("Grad-CAM: where the model looked (red=high attention)", fontsize=15, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.98])
p = os.path.join(FIG, "06_gradcam.png")
fig.savefig(p, dpi=110); plt.close(fig)
print(f"저장: {p}")
print("완료.")
