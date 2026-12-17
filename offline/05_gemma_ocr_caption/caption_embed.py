"""Vector caption (bge-m3, viemb) cho các caption khác nhau của output/caption_final.jsonl -> output/caption_vec/<model>/NNNN.npy.
Chạy lại được: bỏ qua lô đã có. Thứ tự = sort (độ dài, text) nên dựng lại ánh xạ frame -> vector được bằng uniq()."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODELS = {"bge": "BAAI/bge-m3", "viemb": "AITeamVN/Vietnamese_Embedding"}
CHUNK, BATCH = 4096, 32


def uniq(path="output/caption_final.jsonl"):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return rows, sorted({r["text"] for r in rows}, key=lambda t: (len(t), t))


if __name__ == "__main__":
    texts = uniq()[1]
    for e in sys.argv[1:]:
        out = Path("output/caption_vec") / e
        out.mkdir(parents=True, exist_ok=True)
        tok = AutoTokenizer.from_pretrained(MODELS[e])
        m = AutoModel.from_pretrained(MODELS[e], torch_dtype=torch.float16).cuda().eval()
        for ci in range(0, len(texts), CHUNK):
            f = out / f"{ci // CHUNK:04d}.npy"
            if f.exists():
                continue
            res = []
            for i in range(ci, min(ci + CHUNK, len(texts)), BATCH):
                x = tok(texts[i:i + BATCH], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    res.append(torch.nn.functional.normalize(m(**x).last_hidden_state[:, 0].float(), dim=-1).half().cpu().numpy())
            np.save(f.with_suffix(".tmp.npy"), np.concatenate(res))
            f.with_suffix(".tmp.npy").rename(f)
            print(f"{e} {min(ci + CHUNK, len(texts))}/{len(texts)}", flush=True)
