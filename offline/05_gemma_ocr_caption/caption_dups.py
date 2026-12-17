"""Frame gần trùng (SigLIP cos >= THR trong cùng video) khỏi phải caption: ghi {frame_id, reps} -> output/caption_dups_097.jsonl.
reps = tối đa 3 frame được caption giống nhất (giảm dần); caption_merge.py lấy caption của rep đầu tiên đã có.
Frame đã có caption được ưu tiên làm rep. File dùng làm --skip cho gemma_ocr.py."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import glob, json
from multiprocessing import Pool
import numpy as np

# Đã xem ảnh: >= 0,97 là cùng cảnh; 0,95 đã khác người/màn hình.
THR = 0.97
DONE = {json.loads(l)["frame_id"] for f in glob.glob("output/batch*/layer_3/gemma/caption_p3.jsonl") for l in open(f, encoding="utf-8") if l.endswith("\n")}


def one(f):
    e = np.load(f); ids = json.load(open(f[:-4] + "_ids.json")); S = e @ e.T
    reps, dups = [], []
    for i in sorted(range(len(ids)), key=lambda i: ids[i] not in DONE):
        (dups if reps and S[i, reps].max() >= THR else reps).append(i)
    R = np.array(reps)
    return [{"frame_id": ids[i], "reps": [ids[j] for j in R[np.argsort(-S[i, R])[:3]] if S[i, j] >= THR]} for i in dups if ids[i] not in DONE]


if __name__ == "__main__":
    with Pool(12) as p, open("output/caption_dups_097.jsonl", "w", encoding="utf-8") as out:
        n = sum(out.write("".join(json.dumps(r) + "\n" for r in rows)) and len(rows) for rows in p.imap(one, sorted(glob.glob("output/batch*/siglip/*.npy")), chunksize=4))
    print(f"{len(DONE)} frame đã caption, {n} frame trùng bỏ qua")
