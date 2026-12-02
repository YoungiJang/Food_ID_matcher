"""점수 선택의 앞부분(KV) 재사용이 처음부터 계산한 것과 같은 확률을 내는지 확인하고 시간을 잰다 (GPU 필요).

    python scripts/check_score_prefix.py [세트 폴더]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import food_matcher as fm

root = Path(sys.argv[1]) if len(sys.argv) > 1 else fm.MEAL_SETS
name, frames = next(iter(fm.meal_sets(root).items()))
generate = fm.load_vlm(fm.VLM_MODEL, "none", 0)
index = fm.FnddsIndex(rerank=True, cache=fm.DATA / "fndds_embeddings.pt", half=True)
ingredients = fm.fndds_ingredients()
meal = fm.filter_meal_foods([{"set": name, "frames": frames, "foods": [{"name": "noodle soup", "confidence": 1}, {"name": "cola", "confidence": 1}]}])[0]
foods = list(fm.load_meal_items_from(meal).items())
cands = [[index.fndds[i] for i, _ in index.candidates(r, 40)] for _, r in foods]

from PIL import Image
images = [Image.open(f).convert("RGB") for f in frames]
system = fm.score_select_prompt(fm.RULES_V2)
texts = ["\n".join(fm.dish_lines(r) + [f"{fm.SCORE_LABELS[j]}. {d} [{ingredients.get(f, '')}]" for j, (f, d) in enumerate(cs)])
         for (_, r), cs in zip(foods, cands)]
labels = fm.SCORE_LABELS[:40]
for reuse in (False, True, False, True):  # 두 번째 쌍이 워밍업 이후 시간
    t = time.perf_counter()
    p = generate.score(system, images, texts, labels, reuse_prefix=reuse)
    print(f"reuse={reuse} {time.perf_counter() - t:.2f}s top:", [max(range(len(x)), key=x.__getitem__) for x in p])
    if reuse:
        diff = max(abs(a - b) for x, y in zip(p, prev) for a, b in zip(x, y))
        print("max prob difference vs no reuse:", round(diff, 4))
    prev = p
