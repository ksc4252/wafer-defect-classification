"""LSWMD.pkl 구조 파악용 1회성 점검 스크립트."""
import numpy as np
import pandas as pd

PATH = r"C:\Users\ksc42\Documents\wafer-project\data\raw\LSWMD.pkl"

print("[1] 파일 로딩 중... (조금 걸려요)")
df = pd.read_pickle(PATH)

print("\n[2] 전체 형태(행, 열):", df.shape)
print("\n[3] 컬럼 목록:", list(df.columns))

print("\n[4] 첫 행 미리보기:")
for col in df.columns:
    val = df.iloc[0][col]
    if isinstance(val, np.ndarray):
        print(f"  - {col}: ndarray, shape={val.shape}, dtype={val.dtype}")
    else:
        print(f"  - {col}: {repr(val)} (type={type(val).__name__})")

# failureType / trianTestLabel 은 길이1 배열 안에 문자열이 든 경우가 많음 → 평탄화
def flatten_label(x):
    if isinstance(x, np.ndarray):
        return x.item() if x.size == 1 else (x.tolist() if x.size else "")
    return x

print("\n[5] 불량 패턴(failureType) 분포:")
ft = df["failureType"].apply(flatten_label).replace("", "none").astype(str)
print(ft.value_counts(dropna=False).to_string())

print("\n[6] Train/Test 라벨(trianTestLabel) 분포:")
tt = df["trianTestLabel"].apply(flatten_label).replace("", "(unlabeled)").astype(str)
print(tt.value_counts(dropna=False).to_string())

# 웨이퍼 맵 크기 다양성 확인
print("\n[7] 웨이퍼 맵 크기(상위 10종):")
shapes = df["waferMap"].apply(lambda m: m.shape if isinstance(m, np.ndarray) else None)
print(shapes.value_counts().head(10).to_string())

# 웨이퍼 맵 셀 값 종류 (보통 0=빈공간, 1=정상다이, 2=불량다이)
print("\n[8] 웨이퍼 맵 셀 값 종류 (첫 행 기준):", np.unique(df.iloc[0]["waferMap"]))

# 라벨이 달린 데이터만 카운트
labeled = ft[ft != "none"]
print(f"\n[9] 라벨 있는 웨이퍼 수: {len(labeled):,} / 전체 {len(df):,} "
      f"({len(labeled)/len(df)*100:.1f}%)")
