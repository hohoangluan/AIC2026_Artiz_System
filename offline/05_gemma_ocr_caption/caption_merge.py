"""Gộp caption các batch, lấp frame trùng bằng caption của rep đầu có caption -> output/caption_final.jsonl."""
import glob, json

cap = {}
for p in sorted(glob.glob("output/batch*/layer_3/gemma/caption_p3.jsonl")):
    for l in open(p, encoding="utf-8"):
        if l.endswith("\n"):
            r = json.loads(l)
            if r["text"]:
                cap[r["frame_id"]] = r["text"]
n = len(cap)
miss = 0
for r in map(json.loads, open("output/caption_dups_097.jsonl")):
    t = next((cap[x] for x in r["reps"] if x in cap), None)
    if t and r["frame_id"] not in cap:
        cap[r["frame_id"]] = t
    elif not t:
        miss += 1
with open("output/caption_final.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps({"frame_id": k, "text": v}, ensure_ascii=False) + "\n" for k, v in cap.items())
print(f"gốc {n}, sau lấp {len(cap)}, trùng không rep nào có caption {miss}")
