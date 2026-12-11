import os
import pandas as pd

for fname in ["Games.csv", "PlayerStatistics.csv"]:
    if not os.path.exists(fname):
        print(f"{fname}: DOSYA YOK", flush=True)
        continue
    df = pd.read_csv(fname, nrows=5, low_memory=False)
    print(f"=== {fname} COLS ===", df.columns.tolist(), flush=True)
    print(f"=== {fname} SAMPLE ===", df.head(2).to_dict(orient="records"), flush=True)

    # 22600001 içeren satırı bul
    for chunk in pd.read_csv(fname, chunksize=200_000, low_memory=False):
        gcol = [c for c in chunk.columns if "game" in c.lower() and "id" in c.lower()]
        if gcol:
            m = chunk[gcol[0]].astype(str).str.contains("22600001", na=False)
            if m.any():
                print(f"=== {fname} 22600001 MATCH ===", chunk.loc[m].head(2).to_dict(orient="records"), flush=True)
                break
