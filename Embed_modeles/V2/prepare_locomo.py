"""Flatten LoCoMo into chunks (dialogue turns) and questions.
Usage: python -I prepare_locomo.py locomo10.json out_dir"""
import json, re, sys
src, out = sys.argv[1], sys.argv[2]
data = json.load(open(src))
chunks, questions = [], []
for ci, s in enumerate(data):
    conv = s["conversation"]
    for key, turns in conv.items():
        if not (key.startswith("session_") and isinstance(turns, list)):
            continue
        for t in turns:
            text = f'{t["speaker"]}: {t["text"]}'
            if t.get("blip_caption"):
                text += f' [shares a photo: {t["blip_caption"]}]'
            chunks.append({"conv": ci, "dia_id": t["dia_id"], "text": text})
    for q in s["qa"]:
        if q["category"] == 5:          # adversarial / unanswerable: skip
            continue
        ev = sorted(set(re.findall(r"D\d+:\d+", " ".join(q.get("evidence", [])))))
        if ev:
            questions.append({"conv": ci, "question": q["question"],
                              "evidence": ev, "category": q["category"]})
json.dump(chunks, open(f"{out}/chunks.json", "w"))
json.dump(questions, open(f"{out}/questions.json", "w"))
json.dump([c["text"] for c in chunks] + [q["question"] for q in questions],
          open(f"{out}/texts.json", "w"))
print(len(chunks), "chunks,", len(questions), "questions")
