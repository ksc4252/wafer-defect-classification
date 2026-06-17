"""단계 4: CNN 학습 + 평가 (정확도 / 클래스별 F1 / 혼동행렬).

- 입력: data/processed/wafer_dataset.npz
- 출력: models/cnn_best.pt, reports/figures/04_*.png, reports/metrics.txt
- 불균형 대응: class weight(드문 불량 가중) + 증강(회전/뒤집기)
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.append(os.path.dirname(__file__))
from model import WaferCNN

PROC = r"C:\Users\ksc42\Documents\wafer-project\data\processed"
FIG = r"C:\Users\ksc42\Documents\wafer-project\reports\figures"
MODELS = r"C:\Users\ksc42\Documents\wafer-project\models"
REPORTS = r"C:\Users\ksc42\Documents\wafer-project\reports"
os.makedirs(MODELS, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[device] {DEVICE}")

# ---- 데이터 ----
d = np.load(os.path.join(PROC, "wafer_dataset.npz"), allow_pickle=True)
classes = list(d["classes"])
NUM = len(classes)


class WaferDS(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = X.astype(np.float32) / 2.0  # 0/1/2 -> 0/0.5/1.0
        self.y = y.astype(np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.X[i]
        if self.augment:
            if np.random.rand() < 0.5:
                img = np.fliplr(img)
            if np.random.rand() < 0.5:
                img = np.flipud(img)
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k)
        img = np.ascontiguousarray(img)[None, :, :]  # (1,64,64)
        return torch.from_numpy(img), int(self.y[i])


tr = WaferDS(d["X_train"], d["y_train"], augment=True)
va = WaferDS(d["X_val"], d["y_val"])
te = WaferDS(d["X_test"], d["y_test"])
tr_dl = DataLoader(tr, batch_size=128, shuffle=True, num_workers=0)
va_dl = DataLoader(va, batch_size=256)
te_dl = DataLoader(te, batch_size=256)

# ---- 불균형 대응: 클래스 가중치 ----
cw = compute_class_weight("balanced", classes=np.arange(NUM), y=d["y_train"])
cw_t = torch.tensor(cw, dtype=torch.float32, device=DEVICE)
print("[class weights]", {classes[i]: round(float(cw[i]), 2) for i in range(NUM)})

# ---- 학습 준비 ----
model = WaferCNN(NUM).to(DEVICE)
crit = nn.CrossEntropyLoss(weight=cw_t)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=20, gamma=0.3)
EPOCHS = 40


@torch.no_grad()
def evaluate(dl):
    model.eval()
    P, Y = [], []
    for xb, yb in dl:
        out = model(xb.to(DEVICE))
        P.append(out.argmax(1).cpu().numpy())
        Y.append(yb.numpy())
    P, Y = np.concatenate(P), np.concatenate(Y)
    acc = (P == Y).mean()
    f1 = f1_score(Y, P, average="macro")
    return acc, f1, Y, P


# ---- 학습 루프 ----
hist = {"val_acc": [], "val_f1": [], "loss": []}
best_f1, best_state = -1, None
for ep in range(1, EPOCHS + 1):
    model.train()
    ep_loss = 0.0
    for xb, yb in tr_dl:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()
        opt.step()
        ep_loss += loss.item() * len(yb)
    sched.step()
    ep_loss /= len(tr)
    vacc, vf1, _, _ = evaluate(va_dl)
    hist["loss"].append(ep_loss); hist["val_acc"].append(vacc); hist["val_f1"].append(vf1)
    if vf1 > best_f1:
        best_f1 = vf1
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if ep % 5 == 0 or ep == 1:
        print(f"  ep{ep:2d}  loss={ep_loss:.3f}  val_acc={vacc:.3f}  val_macroF1={vf1:.3f}")

# ---- 최고 모델로 테스트 평가 ----
model.load_state_dict(best_state)
torch.save({"state_dict": best_state, "classes": classes}, os.path.join(MODELS, "cnn_best.pt"))
tacc, tf1, Y, P = evaluate(te_dl)
print(f"\n[TEST] accuracy={tacc:.3f}  macro-F1={tf1:.3f}  (best val macroF1={best_f1:.3f})")
report = classification_report(Y, P, target_names=classes, digits=3)
print("\n" + report)

with open(os.path.join(REPORTS, "metrics.txt"), "w", encoding="utf-8") as f:
    f.write(f"TEST accuracy={tacc:.4f}  macro-F1={tf1:.4f}\n\n{report}\n")

# ---- 혼동행렬 그림 (행 정규화) ----
cm = confusion_matrix(Y, P)
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(NUM)); ax.set_yticks(range(NUM))
ax.set_xticklabels(classes, rotation=45, ha="right"); ax.set_yticklabels(classes)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Confusion Matrix (test, acc={tacc:.2f}, macro-F1={tf1:.2f})")
for i in range(NUM):
    for j in range(NUM):
        ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center",
                color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
fig.colorbar(im, fraction=0.046)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "04_confusion_matrix.png"), dpi=120); plt.close(fig)

# ---- 학습 곡선 ----
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(hist["val_acc"], label="val accuracy")
ax.plot(hist["val_f1"], label="val macro-F1")
ax.set_xlabel("epoch"); ax.set_ylabel("score"); ax.set_ylim(0, 1)
ax.legend(); ax.set_title("Validation performance over epochs")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "05_training_curve.png"), dpi=120); plt.close(fig)
print("\n저장: models/cnn_best.pt, reports/metrics.txt, 04_confusion_matrix.png, 05_training_curve.png")
print("완료.")
