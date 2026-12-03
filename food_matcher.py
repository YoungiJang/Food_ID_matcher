"""V-Nutri 음식 ID → USDA FNDDS 음식 매칭 및 영양소 조회.

파이프라인 (오프라인, 처음 한 번. 위에서부터 순서대로):
    prepare      원본 → data/ 가공 데이터 (FNDDS 영양소 표, FNDDS 재료 문서, V-Nutri ID 목록)
    rewrite      LLM 이 레시피마다 FNDDS 식 일반 영문 설명을 생성 (검색 쿼리 재작성)
    retrieve     레시피마다 FNDDS 후보 top-k 검색 (로컬 임베딩 bge-m3 + 키워드, RRF)
    llm-match    선택 모델(Qwen2.5-14B)이 후보 순서를 섞어 5번 고르고 다수결
    llm-review   다른 계열 검토 모델(phi-4)이 선택 결과를 검토해 최종 매핑 확정
    evaluate     정답 매핑 없이 평가 (득표율, 검토 통과율, V-Nutri 실측 영양값과의 일관성)
    judge        평가 전용 심사 모델(Mistral-Small-24B)이 요리와 매칭 항목의 유사도를 1~5점으로 채점

식사 사진 → FNDDS (VLM, 실험 단계. README 9장):
    vlm-describe         VLM(Qwen3-VL-8B)이 식사 사진을 보고 음식 목록(이름, 재료, 조리법, FNDDS 식 설명)을 JSON 으로
    vlm-describe-frames  사진 한 장씩 인식 후 같은 음식끼리 묶기 (실험했으나 더 나빴음)
    meal-filter          양념·소량 항목 제외
    retrieve / llm-match --items ...  같은 검색·선택 절차. llm-match --vlm 이면 VLM 이 사진도 보고 고른다
    meal-nutrients       매핑 + 그램 → 음식별·식사별 영양소
    meal-labels / meal-reference / meal-merge   평가·비교용 입력 만들기
    meal-fast            현재 설정: 모델 상주, v11 인식 → 정리 → 검색 → 점수 선택 (답 기호의 확률, 생성 없음). 식사당 약 16초
    meal-rubric-eval     블라인드 정답 규칙으로 채점 (평가용 식사, 식사 단위 평균 + 95% 구간). 현재 기준 평가 (GPU 불필요)
    meal-gold-eval       개발용 10세트의 참고 정답표로 채점 (GPU 불필요)
    vlm-judge / meal-eval  평가 전용 VLM(Mistral-Small-3.1) 채점. 심사 모델이 약해 참고용

실행 시 (온라인, 매번):
    lookup       V-Nutri dish_id → 매핑 테이블 → FNDDS 영양소 65개 (100g 당)

기타:
    compare      두 매핑 테이블의 차이 목록 생성

사용 예 (자세한 내용은 README.md):
    bash scripts/download_data.sh
    python food_matcher.py prepare
    python food_matcher.py lookup 1 8 --nutrients "Energy (KCAL)" "Protein (G)"

폴더:
    data/raw/   내려받은 원본 (scripts/download_data.sh). 저장소에 포함하지 않는다.
    data/       prepare 와 파이프라인이 만드는 중간 데이터
    results/    매핑 테이블, 평가 결과

prepare / evaluate / compare / lookup 은 표준 라이브러리만 쓴다.
rewrite / retrieve / llm-match / llm-review 는 requirements.txt 의 패키지와 GPU 가 필요하다.
"""
import argparse
import csv
import json
import math
import re
from collections import Counter, OrderedDict, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"
DATA = HERE / "data"
RESULTS = HERE / "results"

FNDDS_SRC = RAW / "fndds"
VNUTRI_DISH_INDEX = RAW / "vnutri" / "dish_index.csv"
VNUTRI_INGREDIENTS = RAW / "vnutri" / "dish_ingredient_nutrition_map.csv"
FNDDS_TABLE = DATA / "fndds_nutrients.csv"       # FNDDS 음식 1행 × 영양소 65열 (100g 당)
FNDDS_RECIPES = DATA / "fndds_recipes.csv"       # FNDDS 음식별 주요 구성 재료 (검색용 문서)
VNUTRI_IDS = DATA / "vnutri_ids.csv"             # V-Nutri dish_id → recipe_key, recipe_name
QUERY_REWRITES = DATA / "query_rewrites.csv"     # rewrite 결과
CANDIDATES = DATA / "retrieval_candidates.csv"   # retrieve 결과
MAPPING_SELECT = RESULTS / "vnutri_fndds_map_select.csv"  # llm-match 결과 (선택 모델 다수결)
MAPPING = RESULTS / "vnutri_fndds_map.csv"                # llm-review 결과 (최종 매핑)

SELECT_MODEL = "Qwen/Qwen2.5-14B-Instruct"
REVIEW_MODEL = "microsoft/phi-4"
JUDGE_MODEL = "mistralai/Mistral-Small-24B-Instruct-2501"  # 평가 전용. 선택·검토 모델과 다른 계열
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
VLM_MODEL = "Qwen/Qwen3-VL-8B-Instruct"                      # 식사 사진 → 음식 인식 (+ 후보 선택)
VLM_JUDGE_MODEL = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"  # 평가 전용 VLM. Qwen 과 다른 계열
MODEL_REVISIONS = {VLM_MODEL: "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",  # 예시 세트를 만든 버전
                   "Qwen/Qwen3-VL-32B-Instruct": "0cfaf48183f594c314753d30a4c4974bc75f3ccb"}  # 인식 크기 비교 실험

MEAL_SETS = RAW / "vlm_examples" / "vlm_examples_20261127"  # 식사 세트: set_XX/frame_*.jpg (외부 공개 금지)

META_COLUMNS = ("fdc_id", "description", "wweia_category", "basis")
MAPPING_COLUMNS = ["recipe_key", "recipe_name", "fdc_id", "fndds_description", "match_type", "confidence", "reason"]
MACROS = ("Protein (G)", "Total lipid (fat) (G)", "Carbohydrate, by difference (G)")


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, header, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in records)


def load_recipes(rewrites=QUERY_REWRITES, items=None):
    """recipe_key → {name, ingredients[], rewrites[]} (vnutri_ids.csv 순서 유지).

    items 가 있으면 V-Nutri 레시피 대신 vlm-describe 결과(식사 사진에서 찾은 음식)를 쓴다.
    """
    if items:
        return load_meal_items(items)
    recipes = OrderedDict((r["recipe_key"], {"name": r["recipe_name"], "ingredients": [], "rewrites": []})
                          for r in read_csv(VNUTRI_IDS))
    for r in read_csv(VNUTRI_INGREDIENTS):
        items = recipes[r["recipe_key"]]["ingredients"]
        if r["ingredient_name"] not in items:
            items.append(r["ingredient_name"])
    if rewrites and Path(rewrites).exists():
        for r in read_csv(rewrites):
            recipes[r["recipe_key"]]["rewrites"].append(r["rewrite"])
    return recipes


# -------------------------------------------------------------------- prepare

def prepare(top_ingredients=5):
    """원본 → FNDDS 영양소 표, FNDDS 재료 문서, V-Nutri ID 목록.

    주의: FNDDS food_nutrient.nutrient_id 는 nutrient.id 가 아니라 nutrient.nutrient_nbr 과 매칭된다.
    """
    foods = read_csv(FNDDS_SRC / "food.csv")
    nutrients = {r["nutrient_nbr"]: r for r in read_csv(FNDDS_SRC / "nutrient.csv") if r["nutrient_nbr"]}
    category = {r["wweia_food_category"]: r["wweia_food_category_description"]
                for r in read_csv(FNDDS_SRC / "wweia_food_category.csv")}

    amounts = defaultdict(dict)
    for r in read_csv(FNDDS_SRC / "food_nutrient.csv"):
        amounts[r["fdc_id"]][r["nutrient_id"]] = r["amount"]
    used = {nbr for per_food in amounts.values() for nbr in per_food}
    nbrs = sorted(used, key=lambda n: float(nutrients[n]["rank"] or 1e9))
    columns = [f'{nutrients[n]["name"]} ({nutrients[n]["unit_name"]})' for n in nbrs]

    rows = []
    for food in foods:
        per_food = amounts.get(food["fdc_id"])
        if not per_food:  # 'Milk, human' 은 영양소 데이터가 없음
            continue
        rows.append([food["fdc_id"], food["description"], category.get(food["food_category_id"], ""), "100g"]
                    + [per_food.get(n, "") for n in nbrs])
    write_csv(FNDDS_TABLE, list(META_COLUMNS) + columns, rows)
    print(f"wrote {FNDDS_TABLE} ({len(rows)} foods x {len(columns)} nutrients)")

    # FNDDS 음식마다 무게가 큰 구성 재료 top_ingredients 개 (재료 이름은 괄호를 뺀 첫 쉼표 앞 부분만)
    recipe = defaultdict(list)
    for r in read_csv(FNDDS_SRC / "input_food.csv"):
        name = re.sub(r"\s*\([^)]*\)", "", r["sr_description"]).split(",")[0].strip()
        recipe[r["fdc_id"]].append((float(r["gram_weight"] or 0), name))
    doc_rows = []
    for fdc_id, desc, *_ in rows:
        names = []
        for _, name in sorted(recipe.get(fdc_id, []), reverse=True):
            if name and name.lower() not in (n.lower() for n in names):
                names.append(name)
        doc_rows.append([fdc_id, desc, "; ".join(names[:top_ingredients])])
    write_csv(FNDDS_RECIPES, ["fdc_id", "description", "ingredients"], doc_rows)
    print(f"wrote {FNDDS_RECIPES}")

    seen, ids = set(), []
    for r in read_csv(VNUTRI_DISH_INDEX):
        ids.append([r["dish_id"], r["recipe_key"], r["recipe_name"]])
        seen.add(r["recipe_key"])
    write_csv(VNUTRI_IDS, ["dish_id", "recipe_key", "recipe_name"], ids)
    print(f"wrote {VNUTRI_IDS} ({len(ids)} dishes, {len(seen)} recipes)")


# --------------------------------------------------------------- llm (공통)

def quantization(quantize):
    import logging

    import torch
    from transformers import BitsAndBytesConfig

    logging.getLogger("bitsandbytes").setLevel(logging.ERROR)  # 8bit 연산마다 반복되는 dtype 변환 경고
    return {"none": None,
            "8bit": BitsAndBytesConfig(load_in_8bit=True),
            "4bit": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)}[quantize]


def load_llm(model_name, quantize="8bit", gpu=0):
    """모델을 GPU 한 장에 올리고 generate(messages) -> str 함수를 돌려준다 (greedy 디코딩).

    GPU 한 장만 쓰는 이유: 개발 서버에서 GPU 간 직접 복사(P2P) 시 값이 깨져, device_map="auto" 로
    여러 장에 나누면 출력이 망가졌다. 14B 급은 bf16(약 29GB)이 24GB 에 안 들어가서 기본값을 8bit(약 16GB)로
    둔다. 48GB GPU 라면 --quantize none 으로 bf16 을 쓸 수 있다.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, quantization_config=quantization(quantize),
                                                 device_map={"": gpu})

    def generate(messages, max_new_tokens=512):
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True).to(model.device)
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    return generate


def ask_json(generate, messages, validate, max_retries=1):
    """generate 출력에서 JSON 을 꺼내 validate(ans) 로 검사한다. validate 는 문제가 있으면 오류 문자열을 돌려준다.

    실패하면 오류를 알려 주고 max_retries 번 다시 묻는다. (ans 또는 None, 시도 기록 list)
    """
    log = []
    for attempt in range(max_retries + 1):
        text = generate(messages)
        ans, error = parse_json(text, validate)
        log.append({"attempt": attempt, "output": text, "error": error})
        if not error:
            return ans, log
        messages = retry_messages(messages, text, error)
    return None, log


def parse_json(text, validate):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        ans = json.loads(m.group(0)) if m else None
        error = validate(ans) if isinstance(ans, dict) else "no JSON object found"
    except json.JSONDecodeError as e:
        ans, error = None, f"invalid JSON: {e}"
    return (ans if not error else None), error


def retry_messages(messages, text, error):
    return messages + [{"role": "assistant", "content": text},
                       {"role": "user", "content": f"Your answer was invalid ({error}). Answer again with the JSON object only."}]


def ask_json_batch(generate, messages_list, validates, max_retries=1, batch_size=5):
    """ask_json 을 여러 질문에 대해 한 번에 한다. 첫 시도는 generate.batch 로 동시에 생성하고, 형식이 틀린 것만 하나씩 다시 묻는다.

    greedy 디코딩이라 질문마다 ask_json 을 따로 부른 것과 같은 답이 나와야 한다 (패딩에 따른 수치 차이만 있음).
    """
    texts = []
    for i in range(0, len(messages_list), batch_size):
        texts += generate.batch(messages_list[i:i + batch_size])
    out = []
    for messages, validate, text in zip(messages_list, validates, texts):
        ans, error = parse_json(text, validate)
        log = [{"attempt": 0, "output": text, "error": error}]
        if error and max_retries:
            ans, more = ask_json(generate, retry_messages(messages, text, error), validate, max_retries - 1)
            log += [{**x, "attempt": x["attempt"] + 1} for x in more]
        out.append((ans, log))
    return out


def dish_lines(recipe):
    lines = [f"Dish: {recipe['name']}", f"Ingredients: {', '.join(recipe['ingredients'])}"]
    if recipe.get("cooking"):  # vlm-describe 결과에만 있음
        lines.append(f"Preparation seen in photos: {recipe['cooking']}")
    return lines


# -------------------------------------------------------------------- rewrite

REWRITE_PROMPT = """You describe a home-cooked dish the way the USDA FNDDS food database names its foods.
FNDDS names are generic and describe what the food is made of, for example:
  "Pasta with tomato-based sauce and meat, home recipe", "Egg omelet or scrambled egg, with vegetables, fat added",
  "Lentil curry with rice", "Cucumber salad, made with Italian dressing", "Fruit smoothie, with whole fruit and dairy".

Given the dish name and its ingredients, write 2 such descriptions:
1. the closest generic dish name (translate non-English or regional dish names into what the dish is),
2. a description of the main components and preparation.
Do not use brand names. Use the ingredient list when the dish name is misleading.

Answer with one JSON object only: {"descriptions": ["...", "..."]}"""


# v2: 설명을 4개로 늘리고 넓은 범주와 다른 표현을 추가 (검색에서 맞는 후보를 놓치는 경우를 줄이려는 것)
REWRITE_PROMPT_V2 = """You describe a home-cooked dish the way the USDA FNDDS food database names its foods.
FNDDS names are generic and describe what the food is made of, for example:
  "Pasta with tomato-based sauce and meat, home recipe", "Egg omelet or scrambled egg, with vegetables, fat added",
  "Lentil curry with rice", "Cucumber salad, made with Italian dressing", "Fruit smoothie, with whole fruit and dairy".

Given the dish name and its ingredients, write 4 such descriptions:
1. the closest generic dish name (translate non-English or regional dish names into what the dish is),
2. a description of the main components and preparation (cooking method, added fat),
3. a broader food category the dish belongs to (e.g. "soup", "sandwich", "stir-fry", "baked dessert"),
4. another FNDDS-style phrasing of the dish, using different words from 1 and 2.
Do not use brand names. Use the ingredient list when the dish name is misleading.

Answer with one JSON object only: {"descriptions": ["...", "...", "...", "..."]}"""
REWRITE_PROMPTS = {"v1": REWRITE_PROMPT, "v2": REWRITE_PROMPT_V2}


def validate_rewrite(ans):
    d = ans.get("descriptions")
    if not isinstance(d, list) or not 1 <= len(d) <= 5 or not all(isinstance(x, str) and x.strip() for x in d):
        return "descriptions must be a list of 1-5 non-empty strings"
    return None


def rewrite(out=QUERY_REWRITES, model_name=SELECT_MODEL, quantize="8bit", gpu=0, prompt="v1"):
    """LLM 이 레시피마다 FNDDS 식 일반 영문 설명을 만든다. retrieve 의 검색 쿼리로 쓴다."""
    recipes = load_recipes(rewrites=None)
    generate = load_llm(model_name, quantize, gpu)
    rows, log = [], []
    for key, r in recipes.items():
        ans, attempts = ask_json(generate, [{"role": "system", "content": REWRITE_PROMPTS[prompt]},
                                            {"role": "user", "content": "\n".join(dish_lines(r))}],
                                 validate_rewrite)
        log.append({"recipe_key": key, "attempts": attempts})
        for text in (ans or {}).get("descriptions", []):
            rows.append([key, text.strip()])
        print(f'{key} {r["name"]} -> {(ans or {}).get("descriptions")}', flush=True)
    write_csv(out, ["recipe_key", "rewrite"], rows)
    write_jsonl(Path(out).with_suffix(".jsonl"), log)
    print(f"wrote {out}")


# ------------------------------------------------------------------- retrieve

STOP = {"and", "with", "or", "of", "the", "a", "recipe", "nfs", "ns", "to", "as", "from", "type", "made"}
RRF_K = 60
DEPTH = 200  # 쿼리별로 RRF 에 넣을 순위 깊이


def tokens(text):
    out = []
    for t in re.findall(r"[a-z]+", text.lower()):
        if len(t) > 3 and t.endswith("es") and not t.endswith("ses"):
            t = t[:-2]
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        if t not in STOP:
            out.append(t)
    return out


def keyword_rank(query, fndds, idf, k, desc_tokens=None):
    """IDF 가중 토큰 겹침(쿼리 기준 recall) + 문자열 유사도 보정으로 FNDDS 순위를 매긴다.

    desc_tokens: FNDDS 이름별 토큰 집합을 미리 계산해 두면 넘긴다 (실행 시 속도).
    """
    q = set(tokens(query))
    if not q:
        return []
    unseen = math.log(len(fndds))  # FNDDS 에 없는 토큰도 분모에는 포함
    q_weight = sum(idf.get(t, unseen) for t in q)
    scored = []
    for j, (fdc_id, desc) in enumerate(fndds):
        overlap = sum(idf.get(t, 0) for t in q & (desc_tokens[j] if desc_tokens else set(tokens(desc)))) / q_weight
        if overlap == 0:
            continue
        sim = SequenceMatcher(None, query.lower(), desc.lower()).ratio()
        scored.append((round(0.8 * overlap + 0.2 * sim, 4), fdc_id, desc))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


def diversify(order, descriptions, k, per_head):
    """설명의 첫 쉼표 앞 부분(예: "Pizza")이 같은 후보는 최대 per_head 개만 남긴다."""
    out, seen = [], Counter()
    for i in order:
        head = descriptions[i].split(",")[0].lower()
        if seen[head] < per_head:
            out.append(i)
            seen[head] += 1
            if len(out) == k:
                break
    return out


class FnddsIndex:
    """FNDDS 검색 색인: 임베딩 모델, FNDDS 이름·구성 재료 임베딩, 키워드 IDF, (선택) 재순위화 모델을 한 번만 준비한다.

    cache 를 주면 FNDDS 임베딩을 그 파일에 저장해 두고 다음부터 읽기만 한다 (실행 시 지연 시간을 줄이려는 것).
    half 이면 임베딩·재순위화 모델을 fp16 으로 올린다. VLM 과 같은 24GB GPU 에 함께 올릴 때 fp32 로는 메모리가 모자랐다.
    """

    def __init__(self, model_name=EMBED_MODEL, rerank=False, cache=None, half=False):
        import torch
        from sentence_transformers import SentenceTransformer

        docs = read_csv(FNDDS_RECIPES)
        self.fndds = [(r["fdc_id"], r["description"]) for r in docs]
        self.descriptions = [d for _, d in self.fndds]
        self.position = {fdc_id: i for i, (fdc_id, _) in enumerate(self.fndds)}
        self.doc_texts = [f'{r["description"]}. Ingredients: {r["ingredients"]}' for r in docs]
        self.desc_tokens = [set(tokens(d)) for d in self.descriptions]
        df = Counter(t for d in self.desc_tokens for t in d)
        self.idf = {t: math.log(len(self.fndds) / c) for t, c in df.items()}

        dtype = {"model_kwargs": {"torch_dtype": torch.float16}} if half else {}
        self.model = SentenceTransformer(model_name, **dtype)
        if cache and Path(cache).exists():
            self.name_emb, self.recipe_emb = (x.to(self.model.device, torch.float16 if half else torch.float32)
                                              for x in torch.load(cache))
        else:
            self.name_emb, self.recipe_emb = self.encode(self.descriptions), self.encode(self.doc_texts)
            if cache:
                torch.save((self.name_emb.cpu(), self.recipe_emb.cpu()), cache)
        self.reranker = None
        if rerank:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(RERANK_MODEL, max_length=512, **dtype)

    def encode(self, texts):
        return self.model.encode(texts, batch_size=256, normalize_embeddings=True, convert_to_tensor=True)

    def candidates(self, r, k, per_head=6, rerank_pool=80, keep_rrf=0):
        """음식(레시피) 하나 → 후보 [(FNDDS 순번, 점수)] top-k. 순위표는 retrieve 의 설명과 같다."""
        with_ingredients = f'{r["name"]}. Ingredients: {", ".join(r["ingredients"][:6])}'
        queries = [r["name"], with_ingredients] + r["rewrites"]
        rankings = (self.encode(queries) @ self.name_emb.T).topk(DEPTH, dim=1).indices.tolist()
        rankings += (self.encode([with_ingredients]) @ self.recipe_emb.T).topk(DEPTH, dim=1).indices.tolist()
        for text in [r["name"]] + r["rewrites"]:
            rankings.append([self.position[fdc_id] for _, fdc_id, _ in
                             keyword_rank(text, self.fndds, self.idf, DEPTH, self.desc_tokens)])

        score = defaultdict(float)
        for ranking in rankings:
            for rk, i in enumerate(ranking):
                score[i] += 1 / (RRF_K + rk)
        order = sorted(score, key=lambda i: -score[i])
        if self.reranker:
            pool = diversify(order, self.descriptions, rerank_pool, per_head)
            query = f'{r["name"]}. Ingredients: {", ".join(r["ingredients"])}'
            relevance = self.reranker.predict([(query, self.doc_texts[i]) for i in pool], batch_size=32)
            rrf_top = diversify(order, self.descriptions, keep_rrf, per_head) if keep_rrf else []
            score = {i: float(s) for i, s in zip(pool, relevance)}
            reranked = sorted(pool, key=lambda i: -score[i])
            kept = set(rrf_top)
            order = rrf_top + [i for i in reranked if i not in kept][:max(k - len(rrf_top), 0)]
            order = sorted(order, key=lambda i: -score.get(i, -1e9))  # 출력 순서는 재순위화 점수
        return [(i, score[i]) for i in diversify(order, self.descriptions, k, per_head)]


def retrieve(out=CANDIDATES, model_name=EMBED_MODEL, k=30, per_head=6, rewrites=QUERY_REWRITES,
             rerank=False, rerank_pool=80, keep_rrf=0, items=None):
    """레시피마다 여러 순위표를 RRF(각 순위표에서 1/(60+순위) 합산)로 합쳐 후보 top-k 를 뽑는다.

    순위표:
    - 임베딩: 쿼리(이름, 이름+식재료, 재작성 설명들) × FNDDS 이름
    - 임베딩: 이름+식재료 × FNDDS 이름+구성 재료 (재료끼리 비교)
    - 키워드: 쿼리(이름, 재작성 설명들) × FNDDS 이름
    rerank 이면 RRF 상위 rerank_pool 개를 크로스 인코더(bge-reranker-v2-m3)로 다시 정렬한 뒤 top-k 를 고른다.
    keep_rrf > 0 이면 재정렬과 관계없이 RRF 상위 keep_rrf 개를 후보에 남긴다 (재순위화가 좋은 후보를 밀어내는 경우 대비).
    크로스 인코더는 (레시피 이름+식재료, FNDDS 이름+구성 재료) 쌍을 함께 읽어 관련도를 매긴다.
    정답 영양값은 쓰지 않는다.
    """
    index = FnddsIndex(model_name, rerank)
    recipes = load_recipes(rewrites, items)
    rows = []
    for key, r in recipes.items():
        for rk, (i, s) in enumerate(index.candidates(r, k, per_head, rerank_pool, keep_rrf), 1):
            rows.append([key, r["name"], "; ".join(r["ingredients"]), rk, round(s, 4),
                         index.fndds[i][0], index.descriptions[i]])
    write_csv(out, ["recipe_key", "recipe_name", "ingredients", "rank", "rrf_score", "fdc_id", "description"], rows)
    print(f"wrote {out} ({len(recipes)} recipes x top-{k})")


# ----------------------------------------------------- llm-match / llm-review

def fndds_ingredients():
    """fdc_id → FNDDS 구성 재료 문자열 (prepare 가 만든 fndds_recipes.csv)."""
    return {r["fdc_id"]: r["ingredients"] for r in read_csv(FNDDS_RECIPES)}


def load_candidates(top, path=CANDIDATES):
    candidates = defaultdict(list)
    for r in read_csv(path):
        if int(r["rank"]) <= top:
            candidates[r["recipe_key"]].append((r["fdc_id"], r["description"]))
    return candidates


def candidate_lines(candidates, ingredients):
    """후보마다 FNDDS 이름과 구성 재료를 함께 보여 준다 (이름만으로는 내용물을 알기 어려움)."""
    return ["Candidates (FNDDS name [its main recipe ingredients]):"] + [
        f"{i}. {desc} [{ingredients.get(fdc_id, '')}]" for i, (fdc_id, desc) in enumerate(candidates, 1)]


# docs/matching_rubric.md 의 규칙을 LLM 용 영문으로 옮긴 것. 둘을 함께 고친다.
RULES = """Rules, in priority order:
1. Choose only from the numbered candidates. Choose 0 when no candidate has the same dish type AND the same main components.
   A wrong dish type is worse than no match: never pick a raw ingredient for a cooked dish, a different dish for a sauce, etc.
2. Dish identity: the candidate must be the same kind of dish (curry, pizza, salad, soup, drink, ...).
3. Main ingredients: the ingredient list overrides the dish name (e.g. a "beef" dish made with plant-based burgers is vegetarian).
4. Preparation: if oil or butter is an ingredient prefer "fat added" / "made with oil"; otherwise "no added fat".
   The dish is home cooked: prefer "home recipe" over "restaurant", "ready-to-heat" or "frozen".
5. Prefer generic entries (NFS, plain) over brands or special variants (reduced sodium, gluten free, decaffeinated, egg white) unless the ingredients say so.
6. For a combination of two dishes, match the first dish named and mention the other in the reason.

match_type: "exact" = same dish and preparation; "approx" = similar dish or main component only; "none" = choice 0."""

# v2: 개발 중 남은 오류 유형(원재료 선택, 조리 방식 불일치, 특수 변형)을 일반 원칙으로 보강한 규칙
RULES_V2 = """Rules, in priority order:
1. Choose only from the numbered candidates. Choose 0 when no candidate has the same dish type AND the same main components.
   A wrong dish type is worse than no match: never pick a raw ingredient for a cooked dish, a different dish for a sauce, etc.
   For a composed dish (balls, cakes, cookies, salads, curries, skewers, pizzas, ...), never choose a single raw ingredient
   or plain staple when a prepared-dish candidate of a similar type exists.
2. Dish identity: the candidate must be the same kind of dish (curry, pizza, salad, soup, drink, ...).
3. Main ingredients: the ingredient list overrides the dish name (e.g. a "beef" dish made with plant-based burgers is vegetarian).
4. Preparation: match the cooking method named in the dish or implied by it (grilled, roasted, fried, baked, raw, no-bake).
   If oil or butter is an ingredient prefer "fat added" / "made with oil"; otherwise "no added fat".
   The dish is home cooked from fresh ingredients: prefer "home recipe" or fresh forms over "restaurant", "ready-to-heat",
   "frozen" or "canned".
5. Prefer generic entries (NFS, plain) over brands or special variants (reduced sodium, gluten free, decaffeinated) unless
   the ingredients say so. Choose an "egg white" entry only if the dish uses egg whites and no whole eggs.
6. For a combination of two dishes, match the first dish named and mention the other in the reason.

match_type: "exact" = same dish and preparation; "approx" = similar dish or main component only; "none" = choice 0."""
RULE_SETS = {"v1": RULES, "v2": RULES_V2}

PHOTO_NOTE = """You also see the photos of the meal (smart-glasses frames from the eater's point of view). The dish
name and ingredients were written by another model from these photos and may be too general or partly wrong:
look at the photos to decide what the food really is (dish type, visible ingredients, preparation), and judge the
candidates against what you see.
"""


def select_prompt(rules, photos=False):
    return f"""You map a home-cooked dish to the single best matching entry of the USDA FNDDS food database.
You are given the dish name, its ingredient list, and a numbered list of FNDDS candidates (in random order),
each with the main ingredients of its FNDDS recipe. Compare ingredients, not only names.
{PHOTO_NOTE if photos else ""}
{rules}

Work in this order and write it into the JSON:
1. "dish_type": what kind of dish this is, in a few words.
2. "main_ingredients": the 1-4 ingredients that dominate the dish's nutrition.
3. "fat_added": true if oil, butter or ghee is an ingredient.
4. "shortlist": the numbers of up to 3 candidates with the same dish type (empty if none).
5. "choice", "match_type", "reason": the final decision among the shortlist (0 if the shortlist is empty).

Answer with one JSON object only:
{{"dish_type": "...", "main_ingredients": ["..."], "fat_added": true, "shortlist": [<n>, ...], "choice": <n or 0>, "match_type": "exact|approx|none", "reason": "<one short sentence>"}}"""


SELECT_PROMPT = select_prompt(RULES)


def validate_selection(n_candidates):
    def validate(ans):
        choice = ans.get("choice")
        if not isinstance(choice, int) or not 0 <= choice <= n_candidates:
            return f"choice must be an integer between 0 and {n_candidates}"
        if ans.get("match_type") not in ("exact", "approx", "none") or (choice == 0) != (ans["match_type"] == "none"):
            return 'match_type must be exact/approx/none, and "none" exactly when choice is 0'
        return None
    return validate


def vote_confidence(share):
    return "high" if share >= 0.8 else "medium" if share >= 0.6 else "low"


def llm_match(out=MAPPING_SELECT, model_name=SELECT_MODEL, top=30, runs=5, seed=0, quantize="8bit", gpu=0,
              rules="v1", items=None, candidates_path=CANDIDATES, vlm=False, none_policy="none"):
    """선택 모델이 레시피마다 후보 순서를 섞어 runs 번 고르고 다수결로 정한다. 정답 영양값은 쓰지 않는다.

    순서를 섞는 이유: LLM 은 목록 앞쪽을 고르는 경향(위치 편향)이 있다. 다수결 득표율(vote_share)을
    confidence 로 쓴다 (0.8 이상 high, 0.6 이상 medium, 그 외 low). 원본 응답은 <out>.jsonl 에 남긴다.
    vlm 이면 선택 모델이 VLM 이고, 음식마다 그 식사의 사진을 함께 보고 고른다 (items 필요).
    none_policy="keep" 이면 다수결이 none 일 때 표를 받은 후보 중 최다 득표, 없으면 검색 1위를 쓴다 (confidence low).
    검토 단계 없이 쓸 때를 위한 것으로, llm-review 의 --none-policy keep 과 같은 이유다.
    """
    candidates = load_candidates(top, candidates_path)
    ingredients = fndds_ingredients()
    recipes = load_recipes(items=items)
    generate = load_vlm(model_name, quantize, gpu) if vlm else load_llm(model_name, quantize, gpu)
    system = select_prompt(RULE_SETS[rules], photos=vlm)

    rows, log = [], []
    for key, r in recipes.items():
        row, entries = vote_select(generate, key, r, candidates[key], system, ingredients, runs, seed, vlm, none_policy,
                                   use_batch=False)
        rows.append(row)
        log += entries
        print(f'{key} {r["name"]} -> {row[3] or "(none)"} [{row[4]}, votes {row[7]}]', flush=True)

    write_csv(out, MAPPING_COLUMNS + ["vote_share", "votes"], rows)
    write_jsonl(Path(out).with_suffix(".jsonl"), log)
    print(f"wrote {out}")


def vote_select(generate, key, r, cands, system, ingredients, runs=5, seed=0, vlm=False, none_policy="none",
                use_batch=True, batch_size=5):
    """음식(레시피) 하나: 후보 순서를 섞어 runs 번 고르고 다수결 → (매핑 행, 로그). llm_match 와 meal_fast 가 함께 쓴다.

    use_batch 이고 generate 에 batch 가 있으면 runs 번의 질문을 한 번에 생성한다 (같은 답, 더 빠름).
    """
    import random

    shown_list, messages_list, orders = [], [], []
    for run in range(runs):
        order = list(range(len(cands)))
        random.Random(f"{seed}-{key}-{run}").shuffle(order)
        shown = [cands[i] for i in order]
        text = "\n".join(dish_lines(r) + candidate_lines(shown, ingredients))
        orders.append(order)
        shown_list.append(shown)
        messages_list.append([{"role": "system", "content": system},
                              {"role": "user", "content": photo_content(r, text) if vlm else text}])
    validates = [validate_selection(len(s)) for s in shown_list]
    if use_batch and hasattr(generate, "batch"):
        answers = ask_json_batch(generate, messages_list, validates, batch_size=batch_size)
    else:
        answers = [ask_json(generate, m, v) for m, v in zip(messages_list, validates)]

    votes, log = [], []  # votes: (fdc_id 또는 "", match_type, reason)
    for run, (shown, order, (ans, attempts)) in enumerate(zip(shown_list, orders, answers)):
        log.append({"recipe_key": key, "run": run, "order": order, "attempts": attempts})
        if ans:
            fdc_id = shown[ans["choice"] - 1][0] if ans["choice"] else ""
            votes.append((fdc_id, ans["match_type"], ans.get("reason", "")))
    if not votes:
        return [key, r["name"], "", "", "none", "low", "LLM output invalid in every run", 0, ""], log
    tally = Counter(v[0] for v in votes)
    rank = {fdc_id: i for i, (fdc_id, _) in enumerate(cands)}
    # 동점이면 검색 순위가 높은 후보, none("")은 동점에서 가장 뒤
    winner = max(tally, key=lambda f: (tally[f], -rank.get(f, len(cands))))
    fallback = ""
    if winner == "" and none_policy == "keep" and cands:
        voted = [f for f in tally if f]
        winner = max(voted, key=lambda f: (tally[f], -rank[f])) if voted else cands[0][0]
        fallback = "선택 다수결이 none → 표를 받은 후보 중 최다 득표 유지" if voted else "선택 다수결이 none → 검색 1위 유지"
    winner_votes = [v for v in votes if v[0] == winner]
    match_type = Counter(v[1] for v in winner_votes).most_common(1)[0][0] if winner_votes else "approx"
    share = round(tally[winner] / runs, 2)
    desc = dict(cands).get(winner, "")
    confidence = "low" if fallback else vote_confidence(share)
    reason = (f"{fallback}. " if fallback else "") + (winner_votes[0][2] if winner_votes else "")
    return [key, r["name"], winner, desc, "approx" if fallback else match_type, confidence, reason,
            share, json.dumps(dict(tally))], log


def review_prompt(rules):
    return f"""You review a proposed mapping of a home-cooked dish to an entry of the USDA FNDDS food database.
Another model chose the proposed entry from the numbered candidates (each shown with the main ingredients of its
FNDDS recipe). Check it independently against the rules, comparing ingredients, not only names.

{rules}

Decide:
- "accept" if the proposed entry is the best candidate under the rules (or, for a proposed 0, if truly no candidate fits).
- "reject" otherwise, and give "better_choice": the number of the best candidate, or 0 if no candidate fits.

Answer with one JSON object only:
{{"verdict": "accept|reject", "better_choice": <n, 0, or null when accepting>, "reason": "<one short sentence>"}}"""


REVIEW_PROMPT = review_prompt(RULES)


def validate_review(n_candidates, proposed):
    def validate(ans):
        if ans.get("verdict") not in ("accept", "reject"):
            return "verdict must be accept or reject"
        if ans["verdict"] == "reject":
            better = ans.get("better_choice")
            if not isinstance(better, int) or not 0 <= better <= n_candidates:
                return f"when rejecting, better_choice must be an integer between 0 and {n_candidates}"
            if better == proposed:
                return "better_choice must differ from the proposed entry when rejecting"
        return None
    return validate


def llm_review(selection=MAPPING_SELECT, out=MAPPING, model_name=REVIEW_MODEL, top=30, quantize="8bit", gpu=0,
               runs=1, seed=0, none_policy="none", rules="v1", items=None, candidates_path=CANDIDATES):
    """검토 모델(선택 모델과 다른 계열)이 선택 결과를 검토하고, 아래 규칙으로 최종 매핑을 정한다.

    - accept: 선택 결과 유지, confidence 는 선택 단계의 득표율 기준
    - reject + 다른 후보 c: 선택 단계에서 c 가 1표 이상 받았으면 c 로 교체, 아니면 유지. 둘 다 confidence low
    - reject + 0(맞는 후보 없음): none_policy="none" 이면 선택 득표율 0.8 미만일 때 none, 아니면 유지.
      none_policy="keep" 이면 항상 선택 결과 유지 (대략 맞는 항목이 매칭 없음보다 영양소 조회에 쓸모 있음).
      어느 쪽이든 confidence low
    runs > 1 이면 후보 순서를 섞어 runs 번 검토하고 판정(accept/reject)과 대안(better_choice)을 다수결로 정한다.
    원본 응답은 <out>.jsonl 에 남긴다.
    """
    import random

    candidates = load_candidates(top, candidates_path)
    ingredients = fndds_ingredients()
    recipes = load_recipes(items=items)
    generate = load_llm(model_name, quantize, gpu)

    rows, log = [], []
    for s in read_csv(selection):
        key, r = s["recipe_key"], recipes[s["recipe_key"]]
        cands = candidates[key]
        answers = []  # (verdict, better fdc_id 또는 "", reason)
        for run in range(runs):
            order = list(range(len(cands)))
            if run:  # 첫 실행은 검색 순서 그대로
                random.Random(f"review-{seed}-{key}-{run}").shuffle(order)
            shown = [cands[i] for i in order]
            number = {fdc_id: i for i, (fdc_id, _) in enumerate(shown, 1)}
            proposed = number.get(s["fdc_id"], 0)
            user = "\n".join(dish_lines(r) + candidate_lines(shown, ingredients)
                             + [f"Proposed: {proposed}. {s['fndds_description']}" if proposed else "Proposed: 0 (no match)"])
            one, attempts = ask_json(generate, [{"role": "system", "content": review_prompt(RULE_SETS[rules])},
                                                {"role": "user", "content": user}],
                                     validate_review(len(shown), proposed))
            log.append({"recipe_key": key, "run": run, "order": order, "attempts": attempts})
            if one:
                better = shown[one["better_choice"] - 1][0] if one["verdict"] == "reject" and one["better_choice"] else ""
                answers.append((one["verdict"], better, one.get("reason", "")))
        if answers:
            verdict_major = Counter(a[0] for a in answers).most_common(1)[0][0]
            chosen = [a for a in answers if a[0] == verdict_major]
            better_major = Counter(a[1] for a in chosen).most_common(1)[0][0] if verdict_major == "reject" else ""
            pick = next(a for a in chosen if a[1] == better_major)
            ans = {"verdict": verdict_major, "better_id": better_major, "reason": pick[2]}
        else:
            ans = None

        votes = json.loads(s["votes"]) if s["votes"] else {}
        share = float(s["vote_share"] or 0)
        fdc_id, desc, match_type, confidence = s["fdc_id"], s["fndds_description"], s["match_type"], s["confidence"]
        if ans is None:
            verdict, better_id, rule = "invalid", "", "검토 출력 오류: 선택 결과 유지(low)"
            confidence = "low"
        elif ans["verdict"] == "accept":
            verdict, better_id, rule = "accept", "", "검토 통과"
        else:
            verdict = "reject"
            better_id = ans["better_id"]
            confidence = "low"
            if better_id and votes.get(better_id):
                fdc_id, desc, match_type = better_id, dict(cands)[better_id], "approx"
                rule = "검토 거부: 선택 단계에서 표를 받은 검토 모델 제안으로 교체"
            elif not better_id and share < 0.8 and none_policy == "none":
                fdc_id, desc, match_type = "", "", "none"
                rule = "검토 거부: 맞는 후보 없음 + 선택 득표율 0.8 미만 → none"
            else:
                rule = "검토 거부: 근거 부족으로 선택 결과 유지"
        reason = s["reason"] if fdc_id == s["fdc_id"] else ans["reason"]
        rows.append([key, s["recipe_name"], fdc_id, desc, match_type, confidence, reason,
                     s["vote_share"], verdict, better_id, ans["reason"] if ans else "", rule])
        print(f'{key} {s["recipe_name"]} -> {desc or "(none)"} [{verdict}; {rule}]', flush=True)

    write_csv(out, MAPPING_COLUMNS + ["vote_share", "review_verdict", "review_choice", "review_reason", "final_rule"],
              rows)
    write_jsonl(Path(out).with_suffix(".jsonl"), log)
    print(f"wrote {out}")


# ---------------------------------------------------------------------- judge

JUDGE_PROMPT = """You are an independent judge of food-database mappings.
A home-cooked dish was mapped to one entry of the USDA FNDDS database, whose nutrient values will be used for the dish.
Rate how well the FNDDS entry represents the dish, considering dish type, main ingredients and preparation.

5 = same dish with the same main ingredients and preparation
4 = same dish; minor differences (variant, cooking fat, a missing side or topping)
3 = similar dish type or only the main component matches
2 = related food but a different dish (e.g. a raw ingredient for a cooked dish, a sauce for a full dish)
1 = wrong food

Answer with one JSON object only: {"score": <1-5>, "reason": "<one short sentence>"}"""


def validate_judgement(ans):
    if not isinstance(ans.get("score"), int) or not 1 <= ans["score"] <= 5:
        return "score must be an integer from 1 to 5"
    return None


def judge(mappings, out_dir=RESULTS / "judge", model_name=JUDGE_MODEL, quantize="4bit", gpu=0):
    """평가 전용 심사 모델(선택·검토 모델과 다른 계열)이 매핑마다 요리와 FNDDS 항목의 유사도를 1~5점으로 매긴다.

    심사 모델은 요리 이름·식재료와 FNDDS 이름·구성 재료만 본다 (매칭 방법, confidence, reason 은 보여 주지 않음).
    매칭 없음(none)은 1점으로 센다. 같은 (recipe_key, fdc_id) 쌍은 한 번만 채점해 여러 매핑을 같은 기준으로 비교한다.
    파이프라인 안에서는 쓰지 않는다 (심사 점수로 후보를 고르면 점수만 오르고 실제 품질은 보장되지 않음).
    """
    recipes = load_recipes()
    ingredients = fndds_ingredients()
    names = {r["fdc_id"]: r["description"] for r in read_csv(FNDDS_RECIPES)}
    tables = {f"{Path(m).parent.name}__{Path(m).stem}": read_csv(m) for m in mappings}  # 예: v2__vnutri_fndds_map
    pairs = sorted({(r["recipe_key"], r["fdc_id"]) for rows in tables.values() for r in rows if r["fdc_id"]})

    generate = load_llm(model_name, quantize, gpu)
    scores, log = {}, []
    for key, fdc_id in pairs:
        r = recipes[key]
        user = "\n".join(dish_lines(r) + [f"FNDDS entry: {names[fdc_id]}",
                                          f"FNDDS recipe ingredients: {ingredients.get(fdc_id, '')}"])
        ans, attempts = ask_json(generate, [{"role": "system", "content": JUDGE_PROMPT},
                                            {"role": "user", "content": user}], validate_judgement)
        log.append({"recipe_key": key, "fdc_id": fdc_id, "attempts": attempts})
        scores[key, fdc_id] = (ans["score"], ans.get("reason", "")) if ans else (None, "judge output invalid")
        print(f'{key} {r["name"]} | {names[fdc_id]} -> {scores[key, fdc_id][0]}', flush=True)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    write_jsonl(Path(out_dir) / "judge_log.jsonl", log)
    summary = {"judge_model": model_name}
    for name, rows in tables.items():
        out_rows, values = [], []
        for r in rows:
            score, reason = scores.get((r["recipe_key"], r["fdc_id"]), (1, "no match")) if r["fdc_id"] else (1, "no match")
            out_rows.append([r["recipe_key"], r["recipe_name"], r["fdc_id"], r["fndds_description"], score, reason])
            if score is not None:
                values.append(score)
        write_csv(Path(out_dir) / f"{name}.csv",
                  ["recipe_key", "recipe_name", "fdc_id", "fndds_description", "judge_score", "judge_reason"], out_rows)
        summary[name] = {"mean_score": round(sum(values) / len(values), 3), "n": len(values),
                         "score_distribution": dict(sorted(Counter(values).items())),
                         "share_ge_4": round(sum(v >= 4 for v in values) / len(values), 3)}
    with open(Path(out_dir) / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# ----------------------------------------------------------------- meal (VLM)
# 스마트글래스 식사 사진 → VLM 이 음식 인식 → 같은 검색·선택 절차로 FNDDS 매칭 → 영양소.
# 음식 하나를 V-Nutri 레시피 하나처럼 다룬다: key "<세트>#<번호>", name·ingredients·rewrites 는 VLM 답에서 온다.

VLM_PROMPT_V3 = """These are frames from smart glasses worn by one person during a meal, in time order. List the foods and drinks that the camera wearer is eating or drinking, including food in the wearer's hand, on the wearer's own plate or bowl, or being picked up by the wearer. Ignore food that clearly belongs to other people. For each item give:
- name: short common English name (e.g. 'rice', 'pizza', 'cola', 'watermelon'); a general name if unsure (e.g. 'noodles', 'fruit', 'drink')
- components: main visible ingredients
- cooking: fried, stir-fried, boiled, steamed, baked, grilled, raw, packaged, or unknown
- amount and unit: how much the wearer seems to eat in this meal (unit: piece, slice, bowl, cup, plate, glass, can, bottle, handful, ...)
- grams: your estimate of the total grams the wearer eats
- confidence: 0.0-1.0
Answer only JSON: {"foods": [{"name": "...", "components": ["..."], "cooking": "...", "amount": 1, "unit": "...", "grams": 0, "confidence": 0.0}]}"""

# v4: 이름을 사진이 보여 주는 만큼 구체적으로, FNDDS 식 설명 2개를 함께 (검색 쿼리로 씀).
# 예시는 예시 세트의 음식과 겹치지 않게 골랐다.
VLM_PROMPT_V4 = """These are frames from smart glasses worn by one person during a meal, in time order. List the foods and drinks that the camera wearer is eating or drinking, including food in the wearer's hand, on the wearer's own plate or bowl, or being picked up by the wearer. Ignore food that clearly belongs to other people, and sauces or condiments on their own.
Look closely before naming a food: name it as specifically as the photos allow, judging from its color, contents, shape and packaging (what kind of soup, noodles, snack, drink, meat or bread it is). Use a general name only when the photos do not show more.
For each item give:
- name: specific common English name (e.g. 'chicken noodle soup' rather than 'soup', 'tortilla chips' rather than 'snack', 'orange juice' rather than 'drink')
- components: main visible ingredients
- cooking: fried, stir-fried, boiled, steamed, baked, grilled, raw, packaged, or unknown
- descriptions: 2 short descriptions of the food in the style of the USDA FNDDS food database, which names foods generically by what they are made of (e.g. "Chicken noodle soup, home recipe", "Tortilla chips, plain", "Orange juice, 100%, freshly squeezed")
- amount and unit: how much the wearer seems to eat in this meal (unit: piece, slice, bowl, cup, plate, glass, can, bottle, handful, ...)
- grams: your estimate of the total grams the wearer eats
- confidence: 0.0-1.0
Answer only JSON: {"foods": [{"name": "...", "components": ["..."], "cooking": "...", "descriptions": ["...", "..."], "amount": 1, "unit": "...", "grams": 0, "confidence": 0.0}]}"""
# v5: v4 + 양념·소스는 따로 적지 않고, 요리 위 토핑·고명은 그 요리에 포함. 음식 하나는 한 번만.
VLM_PROMPT_V5 = VLM_PROMPT_V4.replace(
    "Ignore food that clearly belongs to other people, and sauces or condiments on their own.",
    "Ignore food that clearly belongs to other people. Do not list sauces, condiments, dips or seasonings (e.g. soy sauce, "
    "mustard, salad dressing, salt) as separate items, even when the bottle or dish is visible. Toppings and garnish that are "
    "part of a dish (e.g. cheese on a burger, nuts on a salad) belong to that dish, not to a separate item. List each food once.")
assert VLM_PROMPT_V5 != VLM_PROMPT_V4
# v6: 누가 먹는지와 양은 묻지 않는다. 사진에 보이는 음식·음료의 종류를 모두 구체적으로 (목적: 영양소 DB 매핑).
VLM_PROMPT_V6 = """These are frames from smart glasses worn by one person during a meal, in time order. List every distinct food and drink that appears in the photos: on the table, on plates and in bowls, in anyone's hands, in packages, cups, cans or bottles. Do not decide who eats it, and do not estimate amounts.
Do not list sauces, condiments, dips or seasonings (e.g. soy sauce, mustard, salad dressing, salt) as separate items, even when the bottle or dish is visible. Toppings and garnish that are part of a dish (e.g. cheese on a burger, nuts on a salad) belong to that dish. List each kind of food once.
Look closely before naming a food: name it as specifically as the photos allow, judging from its color, contents, shape, packaging and any readable label (what kind of soup, noodles, snack, drink, meat or bread it is). Use a general name only when the photos do not show more.
For each item give:
- name: specific common English name (e.g. 'chicken noodle soup' rather than 'soup', 'tortilla chips' rather than 'snack', 'orange juice' rather than 'drink')
- components: main visible ingredients
- cooking: fried, stir-fried, boiled, steamed, baked, grilled, raw, packaged, or unknown
- descriptions: 2 short descriptions of the food in the style of the USDA FNDDS food database, which names foods generically by what they are made of (e.g. "Chicken noodle soup, home recipe", "Tortilla chips, plain", "Orange juice, 100%, freshly squeezed")
- confidence: 0.0-1.0 that this food is really in the photos
Answer only JSON: {"foods": [{"name": "...", "components": ["..."], "cooking": "...", "descriptions": ["...", "..."], "confidence": 0.0}]}"""
# v8: v4 에서 양·그램과 '착용자가 먹는' 조건만 뺀다 (목적: 식사에 나온 음식 종류를 DB 에 매핑).
# v6 처럼 '보이는 것 전부'를 요구하면 반복·환각이 늘어서, 뚜렷이 보이는 것만 10개까지로 둔다.
VLM_PROMPT_V8 = """These are frames from smart glasses worn by one person during a meal, in time order. List the foods and drinks of this meal that are clearly visible in the photos, including food in someone's hand, on plates or in bowls, and drinks in cups, cans or bottles. List at most 10 items, the most prominent first, and each kind of food only once.
Do not list sauces, condiments, dips or seasonings (e.g. soy sauce, mustard, salad dressing, salt) as separate items. Toppings and garnish that are part of a dish (e.g. cheese on a burger, nuts on a salad) belong to that dish.
Look closely before naming a food: name it as specifically as the photos allow, judging from its color, contents, shape and packaging (what kind of soup, noodles, snack, drink, meat or bread it is). Use a general name only when the photos do not show more.
For each item give:
- name: specific common English name (e.g. 'chicken noodle soup' rather than 'soup', 'tortilla chips' rather than 'snack', 'orange juice' rather than 'drink')
- components: main visible ingredients
- cooking: fried, stir-fried, boiled, steamed, baked, grilled, raw, packaged, or unknown
- descriptions: 2 short descriptions of the food in the style of the USDA FNDDS food database, which names foods generically by what they are made of (e.g. "Chicken noodle soup, home recipe", "Tortilla chips, plain", "Orange juice, 100%, freshly squeezed")
- confidence: 0.0-1.0 that this food is really in the photos
Answer only JSON: {"foods": [{"name": "...", "components": ["..."], "cooking": "...", "descriptions": ["...", "..."], "confidence": 0.0}]}"""
# v9: v8 + 음료·포장 과자·디저트는 종류와 맛까지 (v8 은 "drink", "snack" 처럼 일반적인 이름이 많아 매핑이 약했다).
# 예시는 예시 세트의 음식과 겹치지 않게 골랐다.
VLM_PROMPT_V9 = VLM_PROMPT_V8.replace(
    "Use a general name only when the photos do not show more.",
    "For drinks, packaged snacks and desserts, say what kind and flavor they are (e.g. 'grape soda', 'lemon iced tea', "
    "'soy milk', 'seaweed crackers', 'corn puffs', 'chocolate mousse cake'), using the color, logo and any readable text on "
    "the can, bottle, carton or bag (the text may be Chinese, Korean or Japanese) and the color of the drink. "
    "Use a general name only when the photos do not show more.")
assert VLM_PROMPT_V9 != VLM_PROMPT_V8
# fast: v8 의 짧은 판. 답 길이가 인식 시간의 대부분이라 재료는 3개, FNDDS 식 설명은 1개, 조리법은 뺀다.
VLM_PROMPT_FAST = """These are frames from smart glasses worn by one person during a meal, in time order. List the foods and drinks of this meal that are clearly visible in the photos, including food in someone's hand, on plates or in bowls, and drinks in cups, cans or bottles. List at most 10 items, the most prominent first, and each kind of food only once.
Do not list sauces, condiments, dips or seasonings (e.g. soy sauce, mustard, salad dressing, salt) as separate items. Toppings and garnish belong to their dish.
Name each food as specifically as the photos allow (what kind of soup, noodles, snack, drink, meat or bread it is).
For each item give: name; components: up to 3 main visible ingredients; description: one short description in the style of the USDA FNDDS food database (e.g. "Chicken noodle soup, home recipe"); confidence: 0.0-1.0 that this food is really in the photos.
Answer only JSON: {"foods": [{"name": "...", "components": ["..."], "description": "...", "confidence": 0.0}]}"""
# names: 이름과 확신도만 짧게. 답을 쓰는 속도가 초당 약 20토큰이라, v8 의 긴 답(250~400토큰)이 인식 시간의 대부분이었다.
VLM_PROMPT_NAMES = """These are frames from smart glasses worn by one person during a meal, in time order. List the foods and drinks of this meal that are clearly visible in the photos, including food in someone's hand, on plates or in bowls, and drinks in cups, cans or bottles. List at most 8 items, the most prominent first, and each kind of food only once.
Do not list sauces, condiments, dips or seasonings (e.g. soy sauce, mustard, salad dressing, salt) as separate items. Toppings and garnish belong to their dish.
Name each food as specifically as the photos allow (what kind of soup, noodles, snack, drink, meat or bread it is), and give your confidence (0.0-1.0) that it is really in the photos.
Answer only JSON: {"foods": [["<name>", <confidence>], ...]}"""
# names2: names 는 이름이 일반적("cup", "drink")이고 확신도를 거의 다 1.0 으로 답해 정확도가 떨어졌다.
# v8 의 구체성 예시를 되살리고, 그릇·컵 같은 용기 이름을 막고, 확신도 구간을 준다.
VLM_PROMPT_NAMES2 = """These are frames from smart glasses worn by one person during a meal, in time order. List the foods and drinks of this meal that are clearly visible in the photos, including food in someone's hand, on plates or in bowls, and drinks in cups, cans or bottles. List at most 8 items, the most prominent first, and each kind of food only once.
Do not list sauces, condiments, dips or seasonings (e.g. soy sauce, mustard, salad dressing, salt) as separate items. Toppings and garnish belong to their dish. Name the food or drink itself, never the container (not "cup", "bowl", "plate", "bottle" or "can").
Look closely before naming a food: name it as specifically as the photos allow, judging from its color, contents, shape and packaging (e.g. 'chicken noodle soup' rather than 'soup', 'tortilla chips' rather than 'snack', 'orange juice' rather than 'drink'). Use a general name only when the photos do not show more.
Confidence that the food is really in the photos: 0.9-1.0 if clearly visible and identifiable, 0.5-0.8 if partly visible or its kind is uncertain, below 0.5 if you are guessing.
Answer only JSON: {"foods": [["<name>", <confidence>], ...]}"""
# v10: v8 에서 FNDDS 식 설명을 2개 → 1개 (v8 은 같은 문장을 두 번 쓰는 경우가 많았다. 답이 짧을수록 인식이 빠르다)
VLM_PROMPT_V10 = VLM_PROMPT_V8.replace(
    '- descriptions: 2 short descriptions of the food in the style of the USDA FNDDS food database, which names foods generically by what they are made of (e.g. "Chicken noodle soup, home recipe", "Tortilla chips, plain", "Orange juice, 100%, freshly squeezed")',
    '- description: one short description of the food in the style of the USDA FNDDS food database, which names foods generically by what they are made of (e.g. "Chicken noodle soup, home recipe", "Tortilla chips, plain", "Orange juice, 100%, freshly squeezed")'
).replace('"descriptions": ["...", "..."]', '"description": "..."')
# v11: v10 + 재료는 3개까지
VLM_PROMPT_V11 = VLM_PROMPT_V10.replace("- components: main visible ingredients", "- components: up to 3 main visible ingredients")
assert VLM_PROMPT_V10 != VLM_PROMPT_V8 and '"description": "..."' in VLM_PROMPT_V10 and VLM_PROMPT_V11 != VLM_PROMPT_V10
VLM_PROMPTS = {"v3": VLM_PROMPT_V3, "v4": VLM_PROMPT_V4, "v5": VLM_PROMPT_V5, "v6": VLM_PROMPT_V6, "v8": VLM_PROMPT_V8,
               "v9": VLM_PROMPT_V9, "fast": VLM_PROMPT_FAST, "names": VLM_PROMPT_NAMES, "names2": VLM_PROMPT_NAMES2,
               "v10": VLM_PROMPT_V10, "v11": VLM_PROMPT_V11}


def normalize_foods(ans):
    """names 프롬프트의 [[이름, 확신도], ...] 를 다른 프롬프트와 같은 [{"name", "confidence"}] 형식으로 바꾼다."""
    foods = ans.get("foods") if isinstance(ans, dict) else None
    if isinstance(foods, list) and foods and all(isinstance(f, list) for f in foods):
        ans["foods"] = [{"name": f[0], "confidence": f[1] if len(f) > 1 and isinstance(f[1], (int, float)) else 1.0}
                        for f in foods if f and isinstance(f[0], str)]
    return ans


def meal_sets(root=MEAL_SETS):
    """세트 이름 → 사진 경로 목록 (frame_1.jpg … 시간 순)."""
    return OrderedDict((d.name, sorted(map(str, d.glob("frame_*.jpg")), key=lambda f: int(re.findall(r"\d+", Path(f).name)[0])))
                       for d in sorted(Path(root).glob("set_*")) if d.is_dir())


def photo_content(item, text, image_size=None):
    """VLM 메시지 내용: 그 식사의 사진들 + 텍스트. image_size 가 있으면 긴 변을 그 크기로 줄인다 (GPU 메모리 절약)."""
    from PIL import Image

    def load(f):
        im = Image.open(f).convert("RGB")
        if image_size and max(im.size) > image_size:
            im.thumbnail((image_size, image_size))
        return im
    return [{"type": "image", "image": load(f)} for f in item["images"]] + [{"type": "text", "text": text}]


def load_vlm(model_name=VLM_MODEL, quantize="none", gpu=0, max_new_tokens=600):
    """VLM 을 GPU 한 장에 올리고 generate(messages) -> str 함수를 돌려준다 (greedy 디코딩).

    메시지 내용은 문자열 또는 [{"type": "image", "image": PIL.Image}, {"type": "text", "text": ...}] 목록.
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    revision = MODEL_REVISIONS.get(model_name)
    processor = AutoProcessor.from_pretrained(model_name, revision=revision)
    model = AutoModelForImageTextToText.from_pretrained(model_name, revision=revision, dtype=torch.bfloat16,
                                                        quantization_config=quantization(quantize),
                                                        device_map={"": gpu}).eval()

    from transformers import StoppingCriteria, StoppingCriteriaList

    def as_parts(messages):
        return [{**m, "content": [{"type": "text", "text": m["content"]}]} if isinstance(m["content"], str) else m
                for m in messages]

    class RepeatStop(StoppingCriteria):
        """같은 "name" 이 세 번째 나오면 멈춘다. 8B VLM 이 목록 상한까지 같은 항목을 반복하는 경우 시간을 아낀다."""

        def __init__(self, start):
            self.start, self.stopped = start, False

        def __call__(self, input_ids, scores, **kwargs):
            if (input_ids.shape[1] - self.start) % 8:
                return False
            names = re.findall(r'"name"\s*:\s*"([^"]+)"', processor.decode(input_ids[0, self.start:], skip_special_tokens=True))
            self.stopped = any(c >= 3 for c in Counter(n.strip().lower() for n in names).values())
            return self.stopped

    def generate(messages, max_new_tokens=max_new_tokens, stop_on_repeat=False):
        inputs = processor.apply_chat_template(as_parts(messages), tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to(model.device, dtype=torch.bfloat16)
        stop = RepeatStop(inputs["input_ids"].shape[1]) if stop_on_repeat else None
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    stopping_criteria=StoppingCriteriaList([stop]) if stop else None)
        text = processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        if stop and stop.stopped:  # 반복에서 끊긴 답: 완성된 항목만 모아 JSON 을 닫는다
            text = '{"foods": [' + ", ".join(re.findall(r"\{[^{}]*\}", text.split("[", 1)[-1])) + "]}"
        return text

    def batch(messages_list, max_new_tokens=max_new_tokens):
        """여러 질문을 한 번에 생성한다 (왼쪽 패딩). 메모리가 모자라면 반으로 나눠 다시 한다.

        다시 시도는 except 블록 밖에서 한다. 블록 안에서 하면 실패한 시도의 텐서를 예외가 붙잡고 있어 메모리가 풀리지 않는다.
        """
        if not messages_list:
            return []
        try:
            processor.tokenizer.padding_side = "left"
            inputs = processor.apply_chat_template([as_parts(m) for m in messages_list], tokenize=True,
                                                   add_generation_prompt=True, return_dict=True, return_tensors="pt",
                                                   padding=True).to(model.device, dtype=torch.bfloat16)
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            return processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        except torch.OutOfMemoryError:
            if len(messages_list) == 1:
                raise
        inputs = output = None
        torch.cuda.empty_cache()
        half = len(messages_list) // 2
        print(f"[batch] out of memory with {len(messages_list)} prompts, splitting", flush=True)
        return batch(messages_list[:half], max_new_tokens) + batch(messages_list[half:], max_new_tokens)

    def score(system, images, texts, labels, reuse_prefix=True):
        """같은 system·사진에 뒷부분(texts)만 다른 질문들 → 질문마다 답 첫 토큰이 labels 중 각 기호일 확률 (labels 끼리 정규화).

        답을 생성하지 않고 입력을 한 번 읽어 확률만 본다 (logits_to_keep=1: 마지막 위치만. 전체 위치의 어휘 점수는 수 GB). reuse_prefix 이면 system 과 사진까지(마지막 <|vision_end|>)를
        한 번만 계산하고 그 KV 캐시를 질문마다 재사용한다. Qwen3-VL 은 사진 토큰 위치가 3차원(M-RoPE)이라
        전체 문장의 위치 값을 get_rope_index 로 구해 앞·뒤 부분에 나눠 넘긴다.
        """
        label_ids = [processor.tokenizer.convert_tokens_to_ids(x) for x in labels]
        vision_end = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        encoded = [processor.apply_chat_template(
            as_parts([{"role": "system", "content": system},
                      {"role": "user", "content": [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": x}]}]),
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device, dtype=torch.bfloat16)
            for x in texts]
        out = []
        with torch.no_grad():
            if not reuse_prefix:
                for e in encoded:
                    logits = model(**e, logits_to_keep=1).logits[0, -1]
                    out.append(torch.softmax(logits[label_ids].float(), -1).tolist())
                return out
            ids0 = encoded[0]["input_ids"][0]
            b = int((ids0 == vision_end).nonzero().max()) + 1
            for e in encoded[1:]:
                assert torch.equal(e["input_ids"][0, :b], ids0[:b]), "prefix differs between questions"
            e0 = encoded[0]
            pos0, _ = model.model.get_rope_index(e0["input_ids"], mm_token_type_ids=e0["mm_token_type_ids"],
                                                 image_grid_thw=e0["image_grid_thw"], attention_mask=e0["attention_mask"])
            from transformers import DynamicCache
            cache = DynamicCache(config=model.config)
            model(input_ids=e0["input_ids"][:, :b], attention_mask=e0["attention_mask"][:, :b], position_ids=pos0[:, :, :b],
                  pixel_values=e0["pixel_values"], image_grid_thw=e0["image_grid_thw"],
                  mm_token_type_ids=e0["mm_token_type_ids"][:, :b], past_key_values=cache, use_cache=True, logits_to_keep=1)
            for e in encoded:
                pos, _ = model.model.get_rope_index(e["input_ids"], mm_token_type_ids=e["mm_token_type_ids"],
                                                    image_grid_thw=e["image_grid_thw"], attention_mask=e["attention_mask"])
                n = e["input_ids"].shape[1]
                logits = model(input_ids=e["input_ids"][:, b:], attention_mask=e["attention_mask"], position_ids=pos[:, :, b:],
                               past_key_values=cache, use_cache=True,
                               cache_position=torch.arange(b, n, device=model.device), logits_to_keep=1).logits[0, -1]
                cache.crop(b - n)  # 뒷부분(n - b 토큰)을 지워 앞부분만 남긴다 (이 버전은 지울 개수를 음수로 받음)
                out.append(torch.softmax(logits[label_ids].float(), -1).tolist())
        return out

    generate.batch = batch
    generate.score = score
    return generate


def validate_foods(ans):
    normalize_foods(ans)
    foods = ans.get("foods")
    if not isinstance(foods, list):
        return "foods must be a list"
    for f in foods:
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not f["name"].strip():
            return "every food needs a non-empty name"
        if "grams" in f and (not isinstance(f["grams"], (int, float)) or f["grams"] < 0):
            return "grams must be a non-negative number"
    return None


def vlm_describe(out, prompt="v4", model_name=VLM_MODEL, quantize="none", gpu=0, root=MEAL_SETS, image_size=None):
    """VLM 이 식사마다 사진을 보고 음식 목록(이름, 재료, 조리법, FNDDS 식 설명 등)을 JSON 으로 답한다.

    보이는 음식을 모두 나열하게 하면(v6) 답이 길어져 600 토큰에서 JSON 이 잘렸다. 그래서 답 길이 한도를 1500 으로 둔다.
    image_size: 사진의 긴 변을 줄여 넣는다. Qwen3-VL-32B 4-bit 는 768px 사진 6장에서 24GB GPU 메모리가 모자랐다.
    """
    generate = load_vlm(model_name, quantize, gpu, max_new_tokens=1500)
    meals, log = [], []
    for name, frames in meal_sets(root).items():
        ans, attempts = ask_json(generate, [{"role": "user", "content": photo_content({"images": frames},
                                                                                     VLM_PROMPTS[prompt], image_size)}],
                                 validate_foods)
        log.append({"set": name, "attempts": attempts})
        meals.append(filter_meal_foods([{"set": name, "frames": frames, "foods": ans["foods"] if ans else []}])[0])
        print(name, "->", "; ".join(f'{f["name"]} {f.get("grams", "")}g' for f in meals[-1]["foods"]) or "(invalid)", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(meals, ensure_ascii=False, indent=1))
    write_jsonl(Path(out).with_suffix(".jsonl"), log)
    print(f"wrote {out}")


# v7: 사진 한 장씩 묻는다. 한 번에 여섯 장의 모든 음식을 나열하게 하면(v6) 같은 항목을 반복하거나 없는 음식을
# 만들어 냈다. 한 장의 답은 짧고, 작은 음식이 잘 보이는 장면에서 찾을 기회가 생긴다. 여러 장의 결과는 vlm-describe 가 합친다.
VLM_PROMPT_FRAME = """This is one frame from smart glasses worn by a person during a meal. List the distinct foods and drinks clearly visible in this frame: on the table, on plates and in bowls, in anyone's hands, in packages, cups, cans or bottles. List at most 8 items, the most clearly visible first, and each kind of food only once. Only list what you can actually see in this frame.
Do not list sauces, condiments, dips or seasonings (e.g. soy sauce, mustard, salad dressing, salt). Toppings and garnish that are part of a dish (e.g. cheese on a burger, nuts on a salad) belong to that dish.
Name each food as specifically as the frame allows, judging from its color, contents, shape, packaging and any readable label (what kind of soup, noodles, snack, drink, meat or bread it is).
For each item give:
- name: specific common English name (e.g. 'chicken noodle soup' rather than 'soup', 'tortilla chips' rather than 'snack', 'orange juice' rather than 'drink')
- components: main visible ingredients
- cooking: fried, stir-fried, boiled, steamed, baked, grilled, raw, packaged, or unknown
- descriptions: 2 short descriptions of the food in the style of the USDA FNDDS food database (e.g. "Chicken noodle soup, home recipe", "Tortilla chips, plain", "Orange juice, 100%, freshly squeezed")
- confidence: 0.0-1.0 that this food is really in the frame
Answer only JSON: {"foods": [{"name": "...", "components": ["..."], "cooking": "...", "descriptions": ["...", "..."], "confidence": 0.0}]}"""

GROUP_PROMPT = """Below are the foods that a model found in individual frames of the same meal, as "<frame>.<item>: name (components)".
The same food usually appears in several frames under slightly different names. Group the items that refer to the same kind
of food or drink. Different names for the same food belong together (e.g. "cola" and "Coca-Cola, canned"; "white rice" and
"steamed rice"), but different foods stay apart even when similar (e.g. "beer" and "cola"; "scrambled egg" and "boiled egg";
"potato chips" and "shrimp chips"). Every item id must appear in exactly one group.
Answer only JSON: {"groups": [["1.1", "3.2"], ["1.2"], ...]}"""


def validate_groups(ids):
    def validate(ans):
        groups = ans.get("groups")
        if not isinstance(groups, list) or not all(isinstance(g, list) and g for g in groups):
            return "groups must be a list of non-empty lists of item ids"
        flat = [i for g in groups for i in g]
        if sorted(flat) != sorted(ids):
            return f"every item id must appear exactly once; ids: {ids}"
        return None
    return validate


def merge_frame_foods(frames_meals, min_support=2, single_conf=None):
    """사진별 음식 + 묶음 → 식사의 음식 목록. 묶음마다 대표 이름은 가장 많이 나온 이름(동률이면 확신도가 높은 쪽).

    support(나온 사진 수)가 min_support 이상인 음식만 남긴다. single_conf 가 있으면 한 장에서만 나왔어도
    확신도가 그 이상이면 남긴다. 빠진 음식은 meal["dropped"] 에 남긴다.
    """
    meals = []
    for m in frames_meals:
        items = {f"{fi}.{ii}": f for fi, foods in enumerate(m["frame_foods"], 1) for ii, f in enumerate(foods, 1)}
        foods, dropped = [], []
        for group in m["groups"]:
            members = [items[i] for i in group]
            names = Counter(f["name"].strip().lower() for f in members)
            rep_ = max(members, key=lambda f: (names[f["name"].strip().lower()], f.get("confidence", 0)))
            cooking = Counter(f.get("cooking", "") for f in members if f.get("cooking") not in ("", "unknown", None))
            components = list(OrderedDict.fromkeys(c for f in members for c in f.get("components", []) if isinstance(c, str)))
            food = {"name": rep_["name"], "components": components[:6], "cooking": cooking.most_common(1)[0][0] if cooking else "",
                    "descriptions": rep_.get("descriptions", []), "confidence": max(f.get("confidence", 0) for f in members),
                    "support": len({i.split(".")[0] for i in group}), "aliases": sorted(names)}
            keep = food["support"] >= min_support or (single_conf is not None and food["confidence"] >= single_conf)
            (foods if keep else dropped).append(food if keep else {**food, "dropped_because": f"support {food['support']}"})
        foods.sort(key=lambda f: -f["support"])
        meals.append({"set": m["set"], "frames": m["frames"], "foods": foods, "dropped": dropped})
    return meals


def vlm_describe_frames(out, model_name=VLM_MODEL, quantize="none", gpu=0, root=MEAL_SETS, min_support=2, single_conf=None):
    """사진마다 VLM 에 음식을 묻고(v7), 같은 음식끼리 묶어(VLM 이 항목 번호만 묶음) 식사의 음식 목록을 만든다.

    사진별 답과 묶음은 <out>.frames.json 에 남겨, meal-merge 로 다른 기준(min_support, single_conf)을 다시 적용할 수 있다.
    """
    generate = load_vlm(model_name, quantize, gpu, max_new_tokens=900)
    raw, log = [], []
    for name, frames in meal_sets(root).items():
        frame_foods = []
        for k, frame in enumerate(frames, 1):
            ans, attempts = ask_json(generate, [{"role": "user", "content": photo_content({"images": [frame]}, VLM_PROMPT_FRAME)}],
                                     validate_foods)
            log.append({"set": name, "frame": k, "attempts": attempts})
            foods = filter_meal_foods([{"set": name, "frames": [frame], "foods": ans["foods"] if ans else []}])[0]["foods"]
            frame_foods.append(foods[:8])
        listing = [f"{fi}.{ii}: {f['name']} ({', '.join(c for c in f.get('components', []) if isinstance(c, str))})"
                   for fi, foods in enumerate(frame_foods, 1) for ii, f in enumerate(foods, 1)]
        ids = [s.split(":")[0] for s in listing]
        groups = []
        if ids:
            ans, attempts = ask_json(generate, [{"role": "system", "content": GROUP_PROMPT},
                                                {"role": "user", "content": "\n".join(listing)}], validate_groups(ids))
            log.append({"set": name, "group": True, "attempts": attempts})
            if ans:
                groups = ans["groups"]
            else:  # 묶음 실패: 같은 이름끼리만 묶는다
                by_name = OrderedDict()
                for s in listing:
                    by_name.setdefault(s.split(": ", 1)[1].split(" (")[0].strip().lower(), []).append(s.split(":")[0])
                groups = list(by_name.values())
        raw.append({"set": name, "frames": frames, "frame_foods": frame_foods, "groups": groups})
        meal = merge_frame_foods(raw[-1:], min_support, single_conf)[0]
        print(name, "->", "; ".join(f'{f["name"]} x{f["support"]}' for f in meal["foods"]),
              "| dropped:", "; ".join(f["name"] for f in meal["dropped"]), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).with_suffix(".frames.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1))
    Path(out).write_text(json.dumps(merge_frame_foods(raw, min_support, single_conf), ensure_ascii=False, indent=1))
    write_jsonl(Path(out).with_suffix(".jsonl"), log)
    print(f"wrote {out}")


def meal_merge(frames_json, out, min_support=2, single_conf=None):
    meals = merge_frame_foods(json.loads(Path(frames_json).read_text()), min_support, single_conf)
    Path(out).write_text(json.dumps(meals, ensure_ascii=False, indent=1))
    print(f"wrote {out} ({sum(len(m['foods']) for m in meals)} foods)")


# 이름만으로 양념임이 분명한 것만 (butter, pepper 처럼 음식 이름에도 쓰이는 단어는 넣지 않음)
CONDIMENTS = re.compile(r"\b(soy sauce|ketchup|mayonnaise|mustard(?! greens)|vinegar|hot sauce|chili sauce|chili oil|sriracha|"
                        r"seasoning|condiment|dipping sauce|salad dressing)\b", re.I)
MIN_GRAMS = 20


def filter_meal_foods(meals, min_confidence=None):
    """양념(간장, 케첩 등)과 MIN_GRAMS g 미만 항목을 뺀다. 영양 기여는 작은데 그램 추정이 틀리면 나트륨·당이 크게 틀린다.

    음식마다 원래 번호(index)를 남겨 키가 바뀌지 않게 하고, 뺀 항목은 meal["dropped"] 에 이유와 함께 남긴다.
    min_confidence 가 있으면 VLM 이 매긴 confidence 가 그보다 낮은 항목도 뺀다 (사진에 없는 음식을 줄이려는 것).
    v8 + 참고 정답표 기준으로 0.8 이 가장 균형이 좋았다 (없는 음식 14→8개, 필수 음식 재현율 그대로).
    같은 이름이 다시 나오면 뺀다. 프롬프트가 길어지면(v6, v9) 8B VLM 이 같은 항목을 목록 상한까지 반복했다.
    """
    for meal in meals:
        kept, dropped, seen = [], meal.get("dropped", []), set()
        for i, f in enumerate(meal["foods"], 1):
            f.setdefault("index", i)
            name = re.sub(r"\s+", " ", f["name"].strip().lower())
            head = re.split(r"\bwith\b", f["name"], maxsplit=1, flags=re.I)[0]  # "Sandwich with ketchup" 은 샌드위치
            why = ("duplicate" if name in seen else
                   "condiment" if CONDIMENTS.search(head) else
                   f"under {MIN_GRAMS} g" if f.get("grams", MIN_GRAMS) < MIN_GRAMS else
                   f"confidence under {min_confidence}" if min_confidence is not None
                   and f.get("confidence", 1) < min_confidence else "")
            seen.add(name)
            (dropped.append({**f, "dropped_because": why}) if why else kept.append(f))
        meal["foods"], meal["dropped"] = kept, dropped
    return meals


def meal_filter(items, out, min_confidence=None):
    meals = filter_meal_foods(json.loads(Path(items).read_text()), min_confidence)
    Path(out).write_text(json.dumps(meals, ensure_ascii=False, indent=1))
    for m in meals:
        if m["dropped"]:
            print(m["set"], "dropped:", "; ".join(f'{f["name"]} ({f["dropped_because"]})' for f in m["dropped"]))
    print(f"wrote {out}")


def load_meal_items(path):
    """vlm-describe 결과 → recipe_key("<세트>#<번호>") → {name, ingredients, rewrites, cooking, images, grams}."""
    items = OrderedDict()
    for meal in json.loads(Path(path).read_text()):
        for i, f in enumerate(meal["foods"], 1):
            cooking = f.get("cooking", "")
            items[f'{meal["set"]}#{f.get("index", i)}'] = {
                "name": f["name"], "ingredients": [c for c in f.get("components", []) if isinstance(c, str)],
                "rewrites": [d for d in f.get("descriptions", []) + [f.get("description")] if isinstance(d, str) and d],
                "cooking": "" if cooking in ("", "unknown") else cooking,
                "images": meal["frames"], "grams": f.get("grams", 0)}
    return items


LABEL_FALLBACK = {"set_01_noodles": ["noodles", "cola"]}  # 라벨 구간 밖이라 라벨이 없음. meta.json 메모 ("사진을 직접 보면 국수와 콜라")


def meal_labels(root=MEAL_SETS):
    """세트 → 사람 라벨 음식 이름 목록 (식탁 단위라 누가 먹었는지는 구분하지 않음)."""
    return OrderedDict((name, json.loads((Path(root) / name / "meta.json").read_text())["human_label_foods"]
                        or LABEL_FALLBACK.get(name, [])) for name in meal_sets(root))


def meal_label_items(out, root=MEAL_SETS):
    """사람 라벨의 음식 이름을 vlm-describe 결과와 같은 형식으로 쓴다. 인식 오류 없이 매핑 단계만 평가하는 입력이다."""
    sets = meal_sets(root)
    meals = [{"set": name, "frames": sets[name], "foods": [{"name": n} for n in labels]}
             for name, labels in meal_labels(root).items()]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(meals, ensure_ascii=False, indent=1))
    print(f"wrote {out} ({sum(len(m['foods']) for m in meals)} foods)")


def meal_reference(out, root=MEAL_SETS):
    """예시 세트의 meta.json 에 들어 있는 기존 파이프라인(VLM 이름 → v8 매칭) 결과를 매핑 CSV 로 옮긴다 (비교 기준)."""
    rows = []
    for name in meal_sets(root):
        meta = json.loads((Path(root) / name / "meta.json").read_text())
        for i, m in enumerate(meta["our_fndds_mapping"], 1):
            rows.append([f"{name}#{i}", m["vlm_name"], m["fdc_id"], m["fndds"], m["match_type"],
                         m["match_confidence"], "", m["grams"]])
    write_csv(out, MAPPING_COLUMNS + ["grams"], rows)
    print(f"wrote {out} ({len(rows)} foods)")


MEAL_NUTRIENTS = ("Energy (KCAL)", "Protein (G)", "Total lipid (fat) (G)", "Carbohydrate, by difference (G)")


def meal_nutrients(mapping, out, items=None):
    """매핑 + 그램 → 음식별, 식사별 영양소 (열량, 단백질, 지방, 탄수화물). 그램은 매핑의 grams 열 또는 VLM 추정값."""
    fndds = {r["fdc_id"]: r for r in read_csv(FNDDS_TABLE)}
    grams = {k: v["grams"] for k, v in load_meal_items(items).items()} if items else {}
    rows, totals = [], OrderedDict()
    for r in read_csv(mapping):
        g = float(r.get("grams") or grams.get(r["recipe_key"], 0))
        per100 = fndds.get(r["fdc_id"])
        eaten = [round(float(per100[c] or 0) * g / 100, 1) if per100 else 0 for c in MEAL_NUTRIENTS]
        rows.append([r["recipe_key"], r["recipe_name"], r["fdc_id"], r["fndds_description"], g] + eaten)
        meal = r["recipe_key"].split("#")[0]
        totals[meal] = [round(a + b, 1) for a, b in zip(totals.get(meal, [0] * len(eaten)), eaten)]
    write_csv(out, ["recipe_key", "food", "fdc_id", "fndds_description", "grams"] + list(MEAL_NUTRIENTS), rows)
    write_csv(Path(out).with_name(Path(out).stem + "_by_meal.csv"), ["set"] + list(MEAL_NUTRIENTS),
              [[m] + v for m, v in totals.items()])
    print(f"wrote {out}")


VLM_JUDGE_PROMPT = """You are an independent judge of a food-logging system. You see photos from smart glasses worn by one person
during a meal. The system says the wearer eats a food it calls "{name}", and it mapped that food to an entry of the USDA FNDDS
food database, whose nutrient values will be used.
Rate how well the FNDDS entry represents the food that the wearer actually eats, judged from the photos.

5 = same food with the same main ingredients and preparation
4 = same food; minor differences (variant, cooking fat, a missing side or topping)
3 = similar food type, or only the main component matches
2 = related but clearly different food (e.g. a plain broth for a soup with solid ingredients, a different kind of snack)
1 = wrong food, or the named food is not in the photos or not eaten by the wearer

Answer with one JSON object only: {{"seen": "<the food you see, in a few words>", "score": <1-5>, "reason": "<one short sentence>"}}"""

# present: 누가 먹었는지는 따지지 않고, 사진에 보이는 그 음식을 FNDDS 항목이 잘 나타내는지
VLM_JUDGE_PROMPT_PRESENT = """You are an independent judge of a food-recognition system. You see photos from smart glasses taken during a
meal. The system says a food it calls "{name}" appears in the photos, and it mapped that food to an entry of the USDA FNDDS
food database, whose nutrient values will be used. It does not matter who eats the food or how much.
Find that food in the photos (it may be small, in someone's hand, in a package or a cup), then rate how well the FNDDS entry
represents it.

5 = same food with the same main ingredients and preparation
4 = same food; minor differences (variant, cooking fat, a missing side or topping)
3 = similar food type, or only the main component matches
2 = related but clearly different food (e.g. a plain broth for a soup with solid ingredients, a different kind of snack)
1 = wrong food, or no such food appears in the photos

Answer with one JSON object only: {{"seen": "<the food you see, in a few words>", "score": <1-5>, "reason": "<one short sentence>"}}"""
VLM_JUDGE_PROMPTS = {"eaten": VLM_JUDGE_PROMPT, "present": VLM_JUDGE_PROMPT_PRESENT}

RECALL_PROMPT = """A human annotator listed the foods and drinks on the table during a meal. A system listed the foods it found in photos
of the same meal. For each human label, give the number of the system food that refers to the same food or drink (a more
specific or more general name for the same food counts, e.g. "drink" and "cola", "snack" and "shrimp chips"), or 0 if none does.
Answer with one JSON object only: {"matches": {"<human label>": <number or 0>, ...}}"""


def validate_recall(labels, n):
    def validate(ans):
        m = ans.get("matches")
        if not isinstance(m, dict) or set(m) != set(labels):
            return f"matches must have exactly these keys: {labels}"
        if not all(isinstance(v, int) and 0 <= v <= n for v in m.values()):
            return f"every value must be an integer from 0 to {n}"
        return None
    return validate


def vlm_judge(mappings, out_dir=RESULTS / "meal" / "judge", model_name=VLM_JUDGE_MODEL, quantize="4bit", gpu=0,
              root=MEAL_SETS, prompt="eaten"):
    """평가 전용 VLM(인식·선택 VLM 과 다른 계열)이 사진을 보고 음식마다 FNDDS 항목이 맞는지 1~5점으로 매긴다.

    심사 모델은 사진, 시스템이 붙인 음식 이름, FNDDS 이름·구성 재료만 본다. 같은 (세트, 이름, fdc_id) 는 한 번만 채점한다.
    prompt="eaten": 착용자가 먹지 않은 음식이면 1점. prompt="present": 사진에 보이기만 하면 된다 (누가 먹는지, 양은 무관).
    빠뜨린 음식은 이 점수에 드러나지 않아서, 사람 라벨(식탁 단위) 중 시스템 음식 목록에 있는 비율(label_recall)을 따로 센다.
    라벨과 시스템 이름의 대응은 심사 모델이 텍스트로 판단한다.
    """
    sets = meal_sets(root)
    ingredients = fndds_ingredients()
    tables = {Path(m).parent.name if Path(m).stem == "map" else Path(m).stem: read_csv(m) for m in mappings}
    pairs = sorted({(r["recipe_key"].split("#")[0], r["recipe_name"].lower(), r["fdc_id"], r["fndds_description"])
                    for rows in tables.values() for r in rows if r["fdc_id"]})

    generate = load_vlm(model_name, quantize, gpu)
    scores, log = {}, []
    for meal, name, fdc_id, desc in pairs:
        text = "\n".join([f"Food named by the system: {name}", f"FNDDS entry: {desc}",
                          f"FNDDS recipe ingredients: {ingredients.get(fdc_id, '')}"])
        ans, attempts = ask_json(generate, [{"role": "system", "content": VLM_JUDGE_PROMPTS[prompt].format(name=name)},
                                            {"role": "user", "content": photo_content({"images": sets[meal]}, text)}],
                                 validate_judgement)
        log.append({"set": meal, "name": name, "fdc_id": fdc_id, "attempts": attempts})
        scores[meal, name, fdc_id] = (ans["score"], ans.get("seen", ""), ans.get("reason", "")) if ans else (None, "", "invalid")
        print(f"{meal} {name} | {desc} -> {scores[meal, name, fdc_id][:2]}", flush=True)

    labels = meal_labels(root)
    recall = {}  # (세트, 시스템 이름 목록) → 라벨별 대응 이름 ("" 이면 놓침)
    for rows in tables.values():
        for meal in sets:
            names = tuple(sorted({r["recipe_name"] for r in rows if r["recipe_key"].split("#")[0] == meal}))
            if (meal, names) in recall or not labels[meal]:
                continue
            text = "\n".join([f"Human labels: {labels[meal]}", "System foods:"] + [f"{i}. {n}" for i, n in enumerate(names, 1)])
            ans, attempts = ask_json(generate, [{"role": "system", "content": RECALL_PROMPT}, {"role": "user", "content": text}],
                                     validate_recall(labels[meal], len(names)))
            log.append({"set": meal, "recall_names": names, "attempts": attempts})
            recall[meal, names] = {k: (names[v - 1] if v else "") for k, v in ans["matches"].items()} if ans else {}

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    write_jsonl(Path(out_dir) / "judge_log.jsonl", log)
    summary = {"judge_model": model_name, "prompt": prompt}
    for tname, rows in tables.items():
        out_rows, values = [], []
        for r in rows:
            meal = r["recipe_key"].split("#")[0]
            score, seen, reason = scores.get((meal, r["recipe_name"].lower(), r["fdc_id"]), (1, "", "no match"))
            out_rows.append([r["recipe_key"], r["recipe_name"], r["fdc_id"], r["fndds_description"], score, seen, reason])
            if score is not None:
                values.append(score)
        write_csv(Path(out_dir) / f"{tname}.csv", ["recipe_key", "food", "fdc_id", "fndds_description", "judge_score",
                                                    "judge_seen", "judge_reason"], out_rows)
        summary[tname] = {"mean_score": round(sum(values) / len(values), 3), "n": len(values),
                          "score_distribution": dict(sorted(Counter(values).items())),
                          "share_ge_4": round(sum(v >= 4 for v in values) / len(values), 3)}
        found, missed = 0, {}
        for meal in sets:
            names = tuple(sorted({r["recipe_name"] for r in rows if r["recipe_key"].split("#")[0] == meal}))
            m = recall.get((meal, names), {})
            found += sum(bool(v) for v in m.values())
            if any(not v for v in m.values()):
                missed[meal] = [k for k, v in m.items() if not v]
        summary[tname]["label_recall"] = round(found / sum(map(len, labels.values())), 3)
        summary[tname]["missed_labels"] = missed
    with open(Path(out_dir) / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# ------------------------------------------------------------- meal-fast (실행 시 경로)
# 모델을 한 번 띄워 두고 식사마다: 인식 1번 → 메모리 안에서 검색 → 식사의 모든 음식을 한 번에 선택 (VLM 호출 2번).
# llm-match --vlm 은 음식마다 5번 다수결이라 음식 4개 식사에 VLM 을 20번 불렀다.

BATCH_SELECT_PROMPT = f"""You map the foods of a meal to entries of the USDA FNDDS food database. You see the photos of the meal
(smart-glasses frames from the eater's point of view). Below are the foods another model found in the photos, each with a numbered
list of FNDDS candidates (FNDDS name [its main recipe ingredients]). The food names may be too general or partly wrong: look at the
photos to decide what each food really is, and choose the best candidate for each food.

{RULES_V2}

Answer with one JSON object only, one entry per food number: {{"choices": {{"1": <candidate number or 0>, "2": ...}}}}"""


def validate_batch(n_candidates):
    def validate(ans):
        c = ans.get("choices")
        if not isinstance(c, dict) or set(c) != {str(i) for i in range(1, len(n_candidates) + 1)}:
            return f"choices must have exactly the keys 1..{len(n_candidates)} (food numbers, as strings)"
        for key, n in zip(c, n_candidates):
            if not isinstance(c[key], int) or not 0 <= c[key] <= n_candidates[int(key) - 1]:
                return f"choice for food {key} must be an integer from 0 to {n_candidates[int(key) - 1]}"
        return None
    return validate


SCORE_LABELS = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + [chr(c) for c in range(ord("a"), ord("z") + 1)]


def score_rules(rules):
    """판단 규칙에서 생성용 문장(0 고르기, reason, match_type)을 빼서 기호 하나만 답하는 점수 선택에 맞춘다."""
    rules = rules.replace("Choose 0 when no candidate has the same dish type AND the same main components.",
                          "If no candidate fits well, choose the closest one.")
    rules = rules.replace(" and mention the other in the reason", "")
    rules = rules.replace("Choose only from the numbered candidates.", "Choose only from the lettered candidates.")
    return rules.split("\n\nmatch_type:")[0]


def score_select_prompt(rules):
    return f"""You map a food seen in photos of a meal to the single best matching entry of the USDA FNDDS food database.
You are given the food name and a lettered list of FNDDS candidates (in random order), each with the main ingredients of its
FNDDS recipe. Compare ingredients, not only names.
{PHOTO_NOTE}
{score_rules(rules)}

Answer with the letter of the best candidate only."""


def score_select(generate, foods, cands, frames, ingredients, runs=3, seed=0, reuse_prefix=True):
    """식사의 음식마다 후보 순서를 섞어 runs 번, 답 기호의 확률을 읽어 평균 → 가장 높은 후보. 생성은 하지 않는다.

    확신도는 평균 확률: 0.8 이상 high, 0.6 이상 medium, 그 외 low (vote_share 열에 평균 확률을 쓴다).
    """
    import random
    from PIL import Image

    images = [Image.open(f).convert("RGB") for f in frames]
    system = score_select_prompt(RULES_V2)
    texts, index = [], []  # index: (음식 번호, 보여 준 후보 순서)
    for n, ((key, r), cs) in enumerate(zip(foods, cands)):
        for run in range(runs):
            order = list(range(len(cs)))
            random.Random(f"{seed}-{key}-{run}").shuffle(order)
            lines = dish_lines(r) + ["Candidates (FNDDS name [its main recipe ingredients]):"] + [
                f"{SCORE_LABELS[j]}. {cs[i][1]} [{ingredients.get(cs[i][0], '')}]" for j, i in enumerate(order)]
            texts.append("\n".join(lines))
            index.append((n, order))
    probs = generate.score(system, images, texts, SCORE_LABELS[:max(len(c) for c in cands)], reuse_prefix) if texts else []
    rows = []
    for n, ((key, r), cs) in enumerate(zip(foods, cands)):
        total = [0.0] * len(cs)
        for (m, order), p in zip(index, probs):
            if m == n:
                for j, i in enumerate(order):
                    total[i] += p[j] / runs
        best = max(range(len(cs)), key=lambda i: (total[i], -i))
        share = round(total[best], 3)
        rows.append([key, r["name"], cs[best][0], cs[best][1], "approx", vote_confidence(share), "", share,
                     json.dumps({cs[i][0]: round(total[i], 3) for i in sorted(range(len(cs)), key=lambda i: -total[i])[:3]})])
    return rows


def meal_fast(out_dir, prompt="v11", top=40, min_confidence=0.8, model_name=VLM_MODEL, quantize="none", gpu=0,
              root=MEAL_SETS, items=None, select="score", stop_on_repeat=True, vote_batch=5, score_runs=3):
    """실행 시 경로: 모델을 한 번 띄워 두고 식사마다 인식 → 검색 → 선택. 단계별 시간을 잰다.

    기본값: v11 인식(설명 1개, 재료 3개까지) + meal-filter + 검색 40개 + 점수 선택(순서 3번 평균, 규칙 v2).
    계산만 빠르게 한다: 모델 상주, FNDDS 임베딩 캐시(data/fndds_embeddings.pt), 5회 다수결을 동시 생성(generate.batch),
    인식에서 같은 이름이 세 번째 나오면 생성 중단(stop_on_repeat. 반복 항목은 어차피 meal-filter 가 뺀다).
    - items 를 주면 인식은 건너뛰고 그 결과를 쓴다
    - select="batch": 식사의 모든 음식 × 후보 top 개를 한 번에 보여 주고 번호만 받는다 (VLM 1번. 더 빠르지만 재현율이 떨어졌다)
    결과: <out_dir>/foods.json, map.csv (llm-match 와 같은 열), timing.csv (식사별 초)
    """
    import time

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    generate = load_vlm(model_name, quantize, gpu, max_new_tokens=900)
    index = FnddsIndex(rerank=True, cache=DATA / "fndds_embeddings.pt", half=True)
    ingredients = fndds_ingredients()
    vote_system = select_prompt(RULES_V2, photos=True)
    print(f"models loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    given = {m["set"]: m for m in json.loads(Path(items).read_text())} if items else {}

    meals, rows, timing, log = [], [], [], []
    for name, frames in meal_sets(root).items():
        t = [time.perf_counter()]
        if name in given:
            meal = given[name]
        else:
            describe = lambda messages: generate(messages, max_new_tokens=300 if prompt.startswith("names") else 1500,
                                                 stop_on_repeat=stop_on_repeat)  # v8 은 vlm-describe 와 같은 한도
            ans, attempts = ask_json(describe, [{"role": "user", "content": photo_content({"images": frames},
                                                                                         VLM_PROMPTS[prompt])}], validate_foods)
            log.append({"set": name, "describe": attempts})
            meal = {"set": name, "frames": frames, "foods": ans["foods"] if ans else []}
        meal = filter_meal_foods([meal], min_confidence)[0]
        meals.append(meal)
        t.append(time.perf_counter())

        foods = list(load_meal_items_from(meal).items())
        cands = [[index.fndds[i] for i, _ in index.candidates(r, top)] for _, r in foods]
        t.append(time.perf_counter())

        if select == "score":
            rows += score_select(generate, foods, cands, frames, ingredients, runs=score_runs) if foods else []
            t.append(time.perf_counter())
            timing.append([name, len(foods)] + [round(b - a, 2) for a, b in zip(t, t[1:])] + [round(t[-1] - t[0], 2)])
            print(name, timing[-1][1:], "|", "; ".join(f"{r[1]} -> {r[3]} ({r[7]})" for r in rows[-len(foods):]) if foods else "",
                  flush=True)
            continue
        if select == "vote":
            for (key, r), cs in zip(foods, cands):
                row, entries = vote_select(generate, key, r, cs, vote_system, ingredients, runs=5, seed=0, vlm=True,
                                           none_policy="keep", batch_size=vote_batch)
                rows.append(row)
                log += entries
            t.append(time.perf_counter())
            timing.append([name, len(foods)] + [round(b - a, 2) for a, b in zip(t, t[1:])] + [round(t[-1] - t[0], 2)])
            print(name, timing[-1][1:], "|", "; ".join(f"{r[1]} -> {r[3]}" for r in rows[-len(foods):]) if foods else "",
                  flush=True)
            continue
        choices = {}
        if foods:
            lines = []
            for n, ((_, r), cs) in enumerate(zip(foods, cands), 1):
                lines += [f"Food {n}: " + " | ".join(dish_lines(r))] + [f"  {i}. {d} [{ingredients.get(f, '')}]"
                                                                       for i, (f, d) in enumerate(cs, 1)]
            ans, attempts = ask_json(generate, [{"role": "system", "content": BATCH_SELECT_PROMPT},
                                                {"role": "user", "content": photo_content({"images": frames}, "\n".join(lines))}],
                                     validate_batch([len(c) for c in cands]))
            log.append({"set": name, "select": attempts})
            choices = ans["choices"] if ans else {}
        t.append(time.perf_counter())

        for n, ((key, r), cs) in enumerate(zip(foods, cands), 1):
            c = choices.get(str(n), 0)
            fdc_id, desc = cs[c - 1] if c else (cs[0] if cs else ("", ""))
            rows.append([key, r["name"], fdc_id, desc, "approx" if not c else "exact", "low" if not c else "medium",
                         "선택 0 또는 출력 오류 → 검색 1위" if not c else "", "", json.dumps({"choice": c})])
        timing.append([name, len(foods)] + [round(b - a, 2) for a, b in zip(t, t[1:])] + [round(t[-1] - t[0], 2)])
        print(name, timing[-1][1:], "|", "; ".join(f"{r[1]} -> {r[3]}" for r in rows[-len(foods):]), flush=True)

    (out_dir / "foods.json").write_text(json.dumps(meals, ensure_ascii=False, indent=1))
    write_csv(out_dir / "map.csv", MAPPING_COLUMNS + ["vote_share", "votes"], rows)
    write_csv(out_dir / "timing.csv", ["set", "n_foods", "describe_s", "retrieve_s", "select_s", "total_s"], timing)
    write_jsonl(out_dir / "log.jsonl", log)
    mean = lambda j: round(sum(x[j] for x in timing) / len(timing), 2)
    print(f"mean seconds per meal: describe {mean(2)}, retrieve {mean(3)}, select {mean(4)}, total {mean(5)}")


def load_meal_items_from(meal):
    """식사 하나(dict) → load_meal_items 와 같은 음식 목록."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump([meal], f)
    try:
        return load_meal_items(f.name)
    finally:
        Path(f.name).unlink()


# 평가 v2 (meal-eval): 심사 모델이 시스템 답을 보기 전에 사진만 보고 음식 목록(블라인드 기준)을 먼저 만든다.
# 시스템 답을 보여 주고 채점하면 심사 모델이 그 답에 끌려간다 (예: "flower bouquet" → Cake 매핑에 5점).
# v1 은 "at most 12 items" 를 목표 개수로 읽어 세트마다 11~12개를 채웠다 (candy, crackers, beer 같은 추측, 꽃까지).
# 개수 표현을 없애고, 음식마다 보이는 사진 번호를 근거로 요구한다. 근거 없는 항목은 버린다.
BLIND_PROMPT = """These are {n} frames from smart glasses worn by one person during a meal, numbered 1 to {n} in order. List the foods and drinks that you can clearly see and identify in the photos: on the table, on plates and in bowls, in anyone's hands, in packages, cups, cans or bottles.
Only list what you can actually see. Do not guess, and do not add items to make the list longer; a short list is fine. Do not list sauces, condiments or seasonings, or objects that are not food.
Name each food as specifically as the photos allow (what kind of soup, noodles, snack, drink, meat, bread or dessert it is). List each kind of food once, the most prominent first, and give the numbers of the frames in which it is clearly visible.
Answer only JSON: {{"foods": [{{"name": "...", "frames": [1, 2]}}]}}"""

MATCH_PROMPT = """An independent annotator listed the foods seen in photos of a meal (reference list). A system listed the foods it found in
the same photos (system list). For each system food, give the number of the reference food that is the same food or drink, or 0
if no reference food is. A more general or more specific name for the same food counts as the same (e.g. "drink" and "cola",
"soup" and "rice porridge", "snack" and "shrimp chips"); different foods do not (e.g. "beer" and "cola", "cake" and "bread").
Answer only JSON: {"matches": {"<system number>": <reference number or 0>, ...}}"""

MAP_SCORE_PROMPT = """Rate how well an entry of the USDA FNDDS food database represents a food, for looking up the food's nutrients.

5 = same food with the same main ingredients and preparation
4 = same food; minor differences (variant, cooking fat, a missing side or topping)
3 = similar food type, or only the main component matches
2 = related but clearly different food (e.g. a plain broth for a soup with solid ingredients, a different kind of snack)
1 = wrong food

Answer only JSON: {"score": <1-5>, "reason": "<one short sentence>"}"""


def validate_matches(n_system, n_ref):
    def validate(ans):
        m = ans.get("matches")
        if not isinstance(m, dict) or set(m) != {str(i) for i in range(1, n_system + 1)}:
            return f"matches must have exactly the keys 1..{n_system} (system numbers, as strings)"
        if not all(isinstance(v, int) and 0 <= v <= n_ref for v in m.values()):
            return f"every value must be an integer from 0 to {n_ref}"
        return None
    return validate


def meal_eval(mappings, out_dir=RESULTS / "meal" / "eval", model_name=VLM_JUDGE_MODEL, quantize="4bit", gpu=0,
              root=MEAL_SETS):
    """사람 확인 없이 식사 매핑을 평가한다. 매칭 파이프라인 안에서는 쓰지 않는다.

    1. 블라인드 기준: 심사 VLM(Qwen 과 다른 계열)이 시스템 답을 보지 않고 사진만 보고 음식 목록을 만든다 (세트당 1번, 캐시).
    2. 인식: 시스템 음식마다 기준 목록의 어느 음식인지 대응시킨다 (텍스트).
       precision = 기준에 있는 시스템 음식 비율 (없는 음식을 만들어 내면 낮아짐)
       recall = 시스템이 찾은 기준 음식 비율
       label_recall = 사람 라벨(식탁 단위) 중 시스템이 찾은 비율 (참고. 기준 목록 자체의 label_recall 도 함께 낸다)
    3. 매핑 (텍스트, 사진 없이 1~5점):
       map_own  = 시스템이 붙인 이름 ↔ FNDDS 항목. 인식이 맞았다고 칠 때 매핑 단계의 품질
       map_seen = 심사 모델이 본 이름 ↔ FNDDS 항목. 기준에 없는 음식은 1점 → 인식과 매핑을 합친 최종 품질
    """
    sets = meal_sets(root)
    labels = meal_labels(root)
    ingredients = fndds_ingredients()
    tables = {Path(m).parent.name if Path(m).stem == "map" else Path(m).stem: read_csv(m) for m in mappings}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generate = load_vlm(model_name, quantize, gpu, max_new_tokens=700)
    log = []

    blind_path = out_dir / "blind_foods.json"
    blind = json.loads(blind_path.read_text()) if blind_path.exists() else {}
    for meal, frames in sets.items():
        if meal not in blind:
            ans, attempts = ask_json(generate, [{"role": "user", "content": photo_content(
                {"images": frames}, BLIND_PROMPT.format(n=len(frames)))}], validate_foods)
            log.append({"set": meal, "blind": True, "attempts": attempts})
            evidenced = [f for f in (ans["foods"] if ans else [])
                         if isinstance(f.get("frames"), list) and any(isinstance(k, int) and 1 <= k <= len(frames) for k in f["frames"])]
            names = list(OrderedDict.fromkeys(f["name"].strip() for f in evidenced))
            blind[meal] = [n for n in names if not CONDIMENTS.search(re.split(r"\bwith\b", n, maxsplit=1, flags=re.I)[0])]
            print(meal, "blind:", "; ".join(blind[meal]), flush=True)
    blind_path.write_text(json.dumps(blind, ensure_ascii=False, indent=1))

    def match(meal, names, ref):
        """시스템 이름 목록 → 기준 목록 번호 (0 = 없음)."""
        if not names or not ref:
            return [0] * len(names)
        text = "\n".join(["Reference list:"] + [f"{i}. {n}" for i, n in enumerate(ref, 1)]
                         + ["System list:"] + [f"{i}. {n}" for i, n in enumerate(names, 1)])
        ans, attempts = ask_json(generate, [{"role": "system", "content": MATCH_PROMPT}, {"role": "user", "content": text}],
                                 validate_matches(len(names), len(ref)))
        log.append({"set": meal, "match": names, "ref": ref, "attempts": attempts})
        return [ans["matches"][str(i)] for i in range(1, len(names) + 1)] if ans else [0] * len(names)

    map_cache = {}

    def map_score(name, fdc_id, desc):
        if (name.lower(), fdc_id) not in map_cache:
            text = "\n".join([f"Food: {name}", f"FNDDS entry: {desc}", f"FNDDS recipe ingredients: {ingredients.get(fdc_id, '')}"])
            ans, attempts = ask_json(generate, [{"role": "system", "content": MAP_SCORE_PROMPT},
                                                {"role": "user", "content": text}], validate_judgement)
            log.append({"food": name, "fdc_id": fdc_id, "attempts": attempts})
            map_cache[name.lower(), fdc_id] = (ans["score"], ans.get("reason", "")) if ans else (None, "invalid")
        return map_cache[name.lower(), fdc_id]

    # 기준 목록 자체가 사람 라벨을 얼마나 덮는지 (심사 모델의 인식 수준 점검)
    label_hits = {meal: match(meal, labels[meal], blind[meal]) for meal in sets if labels[meal]}
    summary = {"judge_model": model_name, "blind_foods_per_set": round(sum(map(len, blind.values())) / len(blind), 2),
               "blind_label_recall": round(sum(sum(1 for v in h if v) for h in label_hits.values())
                                           / sum(map(len, labels.values())), 3)}
    for tname, rows in tables.items():
        out_rows, n_sys, n_hit, ref_found, ref_total, lab_found = [], 0, 0, 0, 0, 0
        own, seen = [], []
        for meal in sets:
            meal_rows = [r for r in rows if r["recipe_key"].split("#")[0] == meal]
            names = [r["recipe_name"] for r in meal_rows]
            hits = match(meal, names, blind[meal])
            n_sys += len(names)
            n_hit += sum(1 for h in hits if h)
            ref_found += len({h for h in hits if h})
            ref_total += len(blind[meal])
            if labels[meal]:
                lab = match(meal, labels[meal], names)
                lab_found += sum(1 for v in lab if v)
            for r, h in zip(meal_rows, hits):
                seen_name = blind[meal][h - 1] if h else ""
                s_own, why_own = map_score(r["recipe_name"], r["fdc_id"], r["fndds_description"]) if r["fdc_id"] else (1, "no match")
                s_seen, why_seen = (map_score(seen_name, r["fdc_id"], r["fndds_description"]) if r["fdc_id"] else (1, "no match")) \
                    if h else (1, "not in reference list")
                own.append(s_own)
                seen.append(s_seen)
                out_rows.append([r["recipe_key"], r["recipe_name"], r["fdc_id"], r["fndds_description"], seen_name,
                                 s_own, s_seen, why_own, why_seen])
        write_csv(out_dir / f"{tname}.csv", ["recipe_key", "food", "fdc_id", "fndds_description", "reference_food",
                                             "map_own", "map_seen", "reason_own", "reason_seen"], out_rows)
        mean = lambda v: round(sum(x for x in v if x is not None) / max(1, sum(x is not None for x in v)), 3)
        summary[tname] = {"n": n_sys, "precision": round(n_hit / max(1, n_sys), 3), "recall": round(ref_found / ref_total, 3),
                          "label_recall": round(lab_found / sum(map(len, labels.values())), 3),
                          "map_own_mean": mean(own), "map_seen_mean": mean(seen),
                          "map_seen_share_ge_4": round(sum(1 for x in seen if x and x >= 4) / max(1, len(seen)), 3)}
        print(tname, summary[tname], flush=True)
    write_jsonl(out_dir / "eval_log.jsonl", log)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def meal_gold_eval(mappings, gold, out_dir=RESULTS / "meal" / "gold_eval"):
    """참고 정답표(gold JSON)로 식사 매핑을 채점한다 (GPU 불필요).

    gold[세트] = {"foods": {id: [설명, required]}, "fdc": {fdc_id: [food id, 1~5점] 또는 "absent"}}
    - precision: 매핑된 음식 중 사진에 있는 음식(정답표의 어떤 음식에 해당)의 비율
    - recall: 필수 음식 중 3점 이상 항목으로 찾은 비율 (recall_any 는 1점 이상)
    - map_mean: 사진에 있는 음식으로 판정된 항목의 평균 점수 (매핑 품질)
    - end_to_end: 모든 항목의 평균, 사진에 없는 음식은 1점 (인식 + 매핑)
    정답표에 없는 (세트, fdc_id) 는 unjudged 로 세고 점수에서 뺀다 → 판정을 추가해야 한다.
    """
    gold = json.loads(Path(gold).read_text())
    tables = {Path(m).parent.name if Path(m).stem == "map" else Path(m).stem: read_csv(m) for m in mappings}
    out_dir = Path(out_dir)
    summary, unjudged = {}, set()
    for tname, rows in tables.items():
        out_rows, hit_scores, e2e, found, found_any = [], [], [], {}, set()
        n = absent = 0
        for r in rows:
            meal = r["recipe_key"].split("#")[0]
            verdict = gold[meal]["fdc"].get(r["fdc_id"]) if r["fdc_id"] else "absent"
            if verdict is None:
                unjudged.add((meal, r["fdc_id"], r["fndds_description"]))
                out_rows.append([r["recipe_key"], r["recipe_name"], r["fdc_id"], r["fndds_description"], "unjudged", ""])
                continue
            n += 1
            if verdict == "absent":
                absent += 1
                e2e.append(1)
                out_rows.append([r["recipe_key"], r["recipe_name"], r["fdc_id"], r["fndds_description"], "absent", 1])
                continue
            food, score = verdict
            hit_scores.append(score)
            e2e.append(score)
            found_any.add((meal, food))
            found[meal, food] = max(found.get((meal, food), 0), score)
            out_rows.append([r["recipe_key"], r["recipe_name"], r["fdc_id"], r["fndds_description"], food, score])
        required = [(m, f) for m, g in gold.items() if m != "_about" for f, (_, req) in g["foods"].items() if req]
        out_dir.mkdir(parents=True, exist_ok=True)
        write_csv(out_dir / f"{tname}.csv", ["recipe_key", "food", "fdc_id", "fndds_description", "gold_food", "score"], out_rows)
        summary[tname] = {
            "n": n, "absent": absent, "precision": round((n - absent) / max(1, n), 3),
            "recall": round(sum(found.get(k, 0) >= 3 for k in required) / len(required), 3),
            "recall_any": round(sum(k in found_any for k in required) / len(required), 3),
            "map_mean": round(sum(hit_scores) / max(1, len(hit_scores)), 3),
            "end_to_end": round(sum(e2e) / max(1, len(e2e)), 3),
            "missed_required": sorted(f"{m}:{f}" for m, f in required if found.get((m, f), 0) < 3)}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    for tname, s in summary.items():
        print(f'{tname:14} n {s["n"]:3} P {s["precision"]:.2f} R {s["recall"]:.2f} (any {s["recall_any"]:.2f}) '
              f'map {s["map_mean"]:.2f} e2e {s["end_to_end"]:.2f}')
    if unjudged:
        print("unjudged (정답표에 판정 추가 필요):", sorted(unjudged))


def meal_rubric_eval(mappings, rubric, split, out_dir=RESULTS / "meal" / "rubric_eval", which="test", seed=0):
    """블라인드 정답 규칙(rubric)으로 식사 매핑을 채점한다 (GPU 불필요).

    rubric["sets"][세트] = [{"name", "required", "match": [[FNDDS 이름 정규식, 점수], ...]}, ...]. 규칙은 결과를 보기 전에 만든다.
    매핑된 FNDDS 이름을 음식마다 규칙에 맞춰 가장 높은 점수의 음식에 대응시킨다. 어디에도 안 맞으면 사진에 없는 음식.
    세트마다 precision(사진에 있는 음식 비율), recall(필수 음식 중 3점 이상으로 찾은 비율), 매핑 점수를 내고,
    같은 식사(split)의 세트끼리 평균한 뒤 식사들을 평균한다. 식사를 다시 뽑는 부트스트랩으로 95% 구간을 낸다.
    """
    import random

    rubric = json.loads(Path(rubric).read_text())["sets"]
    meals = json.loads(Path(split).read_text())[which]
    tables = {Path(m).parent.name if Path(m).stem == "map" else Path(m).stem: read_csv(m) for m in mappings}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def judge(meal_set, desc):
        best = None
        for i, food in enumerate(rubric[meal_set]):
            for pattern, score in food["match"]:
                if re.search(pattern, desc, re.I) and (best is None or score > best[1]):
                    best = (i, score)
        return best

    def mean(v):
        v = [x for x in v if x is not None]
        return sum(v) / len(v) if v else None

    summary = {}
    for tname, rows in tables.items():
        by_set = defaultdict(list)
        for r in rows:
            by_set[r["recipe_key"].split("#")[0]].append(r)
        per_set, out_rows = {}, []
        for s, foods in rubric.items():
            hits, scores, found = 0, [], {}
            items = by_set.get(s, [])
            for r in items:
                j = judge(s, r["fndds_description"]) if r["fdc_id"] else None
                out_rows.append([r["recipe_key"], r["recipe_name"], r["fdc_id"], r["fndds_description"],
                                 foods[j[0]]["name"] if j else "(not in photos)", j[1] if j else ""])
                if j:
                    hits += 1
                    scores.append(j[1])
                    found[j[0]] = max(found.get(j[0], 0), j[1])
            req = [i for i, f in enumerate(foods) if f["required"]]
            per_set[s] = {"n": len(items), "precision": hits / len(items) if items else None,
                          "recall": sum(found.get(i, 0) >= 3 for i in req) / len(req) if req else None,
                          "map": mean(scores), "missed": [foods[i]["name"] for i in req if found.get(i, 0) < 3]}
        write_csv(out_dir / f"{tname}.csv", ["recipe_key", "food", "fdc_id", "fndds_description", "gold_food", "score"], out_rows)
        meal_scores = {m: {k: mean([per_set[s][k] for s in sets]) for k in ("precision", "recall", "map")}
                       for m, sets in meals.items()}
        rng = random.Random(seed)
        names = list(meal_scores)
        res = {"n_sets": len(rubric), "n_meals": len(names), "n_items": sum(v["n"] for v in per_set.values())}
        for k in ("precision", "recall", "map"):
            vals = [meal_scores[m][k] for m in names]
            boots = sorted(mean([vals[rng.randrange(len(vals))] for _ in vals]) or 0 for _ in range(2000))
            res[k] = round(mean(vals), 3)
            res[f"{k}_ci95"] = [round(boots[50], 3), round(boots[1949], 3)]
        res["per_set"] = per_set
        summary[tname] = res
        print(f'{tname:22} items {res["n_items"]:3} | P {res["precision"]:.3f} {res["precision_ci95"]} | '
              f'R {res["recall"]:.3f} {res["recall_ci95"]} | map {res["map"]:.2f} {res["map_ci95"]}', flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


# ------------------------------------------------------- evaluate / compare

def energy_share(protein, fat, carb):
    energy = 4 * protein + 9 * fat + 4 * carb
    return (4 * protein / energy, 9 * fat / energy, 4 * carb / energy) if energy else None


def macro_distance_fn():
    """(fdc_id, recipe_key) → FNDDS 와 V-Nutri 실측값의 단백질·지방·탄수화물 열량 비율 L1 거리 (0~2).

    V-Nutri 에는 무게가 없어서 절대량 대신 비율을 비교한다. 매칭 단계에서는 쓰지 않는 독립 지표다.
    계산할 수 없으면(매칭 없음, 열량 0) "" 를 돌려준다.
    """
    fndds = {r["fdc_id"]: r for r in read_csv(FNDDS_TABLE)}
    truth = {}
    for r in read_csv(VNUTRI_DISH_INDEX):
        truth.setdefault(r["recipe_key"], energy_share(
            float(r["total_protein_g"]), float(r["total_fat_g"]), float(r["total_carbs_g"])))

    def distance(fdc_id, key):
        row = fndds.get(fdc_id)
        a, b = (energy_share(*(float(row[c]) for c in MACROS)) if row else None), truth[key]
        return round(sum(abs(x - y) for x, y in zip(a, b)), 2) if a and b else ""
    return distance


def evaluate(mapping=MAPPING, others=(), out=RESULTS / "eval_report.json"):
    """정답 매핑 없이 매핑 테이블을 평가한다.

    - 분포: match_type, confidence
    - 일관성: 선택 모델 득표율(순서를 섞어도 같은 답을 내는가), 검토 모델 통과율
    - 영양 일관성: V-Nutri 실측값과의 열량 비율 거리. 매칭에 쓰지 않은 독립 지표이고,
      confidence 가 높을수록 거리가 작아야 confidence 가 의미가 있다
    - 다른 매핑(others)과의 일치율 (참고용)
    """
    rows = read_csv(mapping)
    distance = macro_distance_fn()
    dists = {r["recipe_key"]: distance(r["fdc_id"], r["recipe_key"]) for r in rows}

    def mean(values):
        values = [v for v in values if v != ""]
        return round(sum(values) / len(values), 3) if values else None

    report = {
        "mapping": str(mapping),
        "n": len(rows),
        "match_type": dict(Counter(r["match_type"] for r in rows)),
        "confidence": dict(Counter(r["confidence"] for r in rows)),
        "macro_dist_mean": mean(dists.values()),
        "macro_dist_by_confidence": {c: mean(dists[r["recipe_key"]] for r in rows if r["confidence"] == c)
                                     for c in ("high", "medium", "low")},
    }
    if "vote_share" in rows[0]:
        report["vote_share_mean"] = mean(float(r["vote_share"]) for r in rows if r["vote_share"])
    if "review_verdict" in rows[0]:
        report["review_verdict"] = dict(Counter(r["review_verdict"] for r in rows))
        report["final_rule"] = dict(Counter(r["final_rule"] for r in rows))
    by_key = {r["recipe_key"]: r["fdc_id"] for r in rows}
    report["agreement"] = {}
    for other in others:
        other_rows = read_csv(other)
        report["agreement"][str(other)] = {
            "same_fdc_id": sum(by_key[o["recipe_key"]] == o["fdc_id"] for o in other_rows),
            "macro_dist_mean": mean(distance(o["fdc_id"], o["recipe_key"]) for o in other_rows),
        }

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def compare(base, new, out):
    """두 매핑의 차이 목록: fdc_id 가 다르거나, new 의 confidence 가 low 이거나 match_type 이 none 인 항목."""
    base_rows = {r["recipe_key"]: r for r in read_csv(base)}
    new_rows = read_csv(new)
    distance = macro_distance_fn()

    header = ["recipe_key", "recipe_name", "flag",
              "new_fdc_id", "new_description", "new_match_type", "new_confidence", "new_reason", "new_macro_dist",
              "base_fdc_id", "base_description", "base_reason", "base_macro_dist"]
    queue, agree = [], 0
    for r in new_rows:
        key, old = r["recipe_key"], base_rows[r["recipe_key"]]
        same = r["fdc_id"] == old["fdc_id"]
        agree += same
        flags = [x for x, hit in [("different", not same), ("low", r.get("confidence") == "low"),
                                  ("none", r["match_type"] == "none")] if hit]
        if flags:
            queue.append([key, r["recipe_name"], "+".join(flags),
                          r["fdc_id"], r["fndds_description"], r["match_type"], r.get("confidence", ""),
                          r.get("reason", ""), distance(r["fdc_id"], key),
                          old["fdc_id"], old["fndds_description"], old.get("reason", ""), distance(old["fdc_id"], key)])
    write_csv(out, header, queue)
    print(f"agree {agree}/{len(new_rows)}, flagged {len(queue)} -> {out}")


# --------------------------------------------------------------------- lookup

def _to_number(value):
    return float(value) if value != "" else None


class NutrientLookup:
    """V-Nutri dish_id → vnutri_ids.csv(recipe_key) → 매핑 테이블(fdc_id) → FNDDS 영양소(100g 당)."""

    def __init__(self, mapping=MAPPING, vnutri_ids=VNUTRI_IDS, fndds=FNDDS_TABLE):
        self.dishes = {r["dish_id"]: r for r in read_csv(vnutri_ids)}
        self.mapping = {r["recipe_key"]: r for r in read_csv(mapping)}
        rows = read_csv(fndds)
        self.fndds = {r["fdc_id"]: r for r in rows}
        self.nutrient_columns = [c for c in rows[0] if c not in META_COLUMNS]

        missing = [k for k, m in self.mapping.items() if m["fdc_id"] and m["fdc_id"] not in self.fndds]
        if missing:
            raise ValueError(f"FNDDS 에 없는 fdc_id 가 매핑에 있음: {missing}")

    def lookup(self, dish_id, nutrients=None):
        """V-Nutri dish_id 하나에 대한 매칭 정보와 100g 당 영양소를 반환한다."""
        dish = self.dishes.get(str(dish_id))
        if dish is None:
            raise KeyError(f"알 수 없는 V-Nutri dish_id: {dish_id}")
        return {"dish_id": dish["dish_id"], **self.lookup_recipe(dish["recipe_key"], nutrients)}

    def lookup_recipe(self, recipe_key, nutrients=None):
        m = self.mapping.get(recipe_key)
        if m is None:
            raise KeyError(f"매핑되지 않은 recipe_key: {recipe_key}")
        columns = nutrients or self.nutrient_columns
        unknown = [c for c in columns if c not in self.nutrient_columns]
        if unknown:
            raise KeyError(f"알 수 없는 영양소 열: {unknown}")
        row = self.fndds.get(m["fdc_id"])  # match_type 'none' 이면 fdc_id 가 비어 있음
        return {
            "recipe_key": recipe_key,
            "recipe_name": m["recipe_name"],
            "fdc_id": m["fdc_id"] or None,
            "fndds_description": row["description"] if row else None,
            "match_type": m["match_type"],
            "confidence": m.get("confidence"),
            "note": m.get("reason", ""),
            "basis": row["basis"] if row else None,
            "nutrients": {c: _to_number(row[c]) if row else None for c in columns},
        }


def print_lookup(dish_ids, nutrients, as_json, mapping):
    lk = NutrientLookup(mapping=mapping)
    results = [lk.lookup(d, nutrients) for d in dish_ids]
    if as_json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return
    for r in results:
        if r["fdc_id"] is None:
            print(f'[{r["dish_id"]}] {r["recipe_name"]} → 매칭 없음 ({r["match_type"]})')
        else:
            print(f'[{r["dish_id"]}] {r["recipe_name"]} → {r["fndds_description"]} '
                  f'(fdc_id {r["fdc_id"]}, {r["match_type"]}/{r["confidence"]}, per {r["basis"]})')
        if r["note"]:
            print(f'    note: {r["note"]}')
        for name, value in r["nutrients"].items():
            print(f"    {name}: {value}")


# ----------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", help="원본 → data/ 가공 데이터")

    def llm_options(s, model):
        s.add_argument("--model", default=model)
        s.add_argument("--quantize", choices=["none", "8bit", "4bit"], default="8bit")
        s.add_argument("--gpu", type=int, default=0, help="모델을 올릴 GPU 번호 (한 장만 사용)")

    s = sub.add_parser("rewrite", help="LLM 쿼리 재작성 → data/query_rewrites.csv")
    s.add_argument("--out", type=Path, default=QUERY_REWRITES)
    s.add_argument("--prompt", choices=sorted(REWRITE_PROMPTS), default="v1", help="재작성 프롬프트 버전")
    llm_options(s, SELECT_MODEL)

    s = sub.add_parser("retrieve", help="후보 검색 → data/retrieval_candidates.csv")
    s.add_argument("--out", type=Path, default=CANDIDATES)
    s.add_argument("--model", default=EMBED_MODEL)
    s.add_argument("--rewrites", type=Path, default=QUERY_REWRITES)
    s.add_argument("-k", type=int, default=30)
    s.add_argument("--per-head", type=int, default=6)
    s.add_argument("--rerank", action="store_true", help="크로스 인코더로 후보 재정렬")
    s.add_argument("--rerank-pool", type=int, default=80)
    s.add_argument("--keep-rrf", type=int, default=0, help="재순위화와 관계없이 남길 RRF 상위 후보 수")
    s.add_argument("--items", type=Path, help="V-Nutri 레시피 대신 쓸 vlm-describe 결과")

    s = sub.add_parser("llm-match", help="선택 모델 다수결 → results/vnutri_fndds_map_select.csv")
    s.add_argument("--out", type=Path, default=MAPPING_SELECT)
    s.add_argument("--top", type=int, default=30, help="LLM 에 보여 줄 후보 수")
    s.add_argument("--runs", type=int, default=5, help="후보 순서를 섞어 실행할 횟수")
    s.add_argument("--rules", choices=sorted(RULE_SETS), default="v1", help="판단 규칙 버전")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--items", type=Path, help="V-Nutri 레시피 대신 쓸 vlm-describe 결과")
    s.add_argument("--candidates", type=Path, default=CANDIDATES)
    s.add_argument("--vlm", action="store_true", help="선택 모델이 VLM: 음식마다 식사 사진을 함께 본다 (--items 필요)")
    s.add_argument("--none-policy", choices=["none", "keep"], default="none",
                   help="다수결이 '맞는 후보 없음'일 때: none 으로 둘지, 표를 받은 후보(없으면 검색 1위)를 쓸지")
    llm_options(s, SELECT_MODEL)

    s = sub.add_parser("llm-review", help="검토 모델 → results/vnutri_fndds_map.csv (최종)")
    s.add_argument("--selection", type=Path, default=MAPPING_SELECT)
    s.add_argument("--out", type=Path, default=MAPPING)
    s.add_argument("--top", type=int, default=30)
    s.add_argument("--runs", type=int, default=1, help="후보 순서를 섞어 검토할 횟수 (다수결)")
    s.add_argument("--rules", choices=sorted(RULE_SETS), default="v1", help="판단 규칙 버전")
    s.add_argument("--none-policy", choices=["none", "keep"], default="none",
                   help="검토 모델이 '맞는 후보 없음'이라고 할 때: none 으로 바꿀지, 선택 결과를 유지할지")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--items", type=Path, help="V-Nutri 레시피 대신 쓸 vlm-describe 결과")
    s.add_argument("--candidates", type=Path, default=CANDIDATES)
    llm_options(s, REVIEW_MODEL)

    s = sub.add_parser("judge", help="평가 전용 심사 모델이 매핑을 1~5점으로 채점 → results/judge/")
    s.add_argument("mappings", type=Path, nargs="+", help="채점할 매핑 CSV (여러 개 가능)")
    s.add_argument("--out-dir", type=Path, default=RESULTS / "judge")
    llm_options(s, JUDGE_MODEL)
    s.set_defaults(quantize="4bit")

    s = sub.add_parser("vlm-describe", help="식사 사진 → VLM 이 찾은 음식 목록 (JSON)")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--prompt", choices=sorted(VLM_PROMPTS), default="v4")
    s.add_argument("--sets", type=Path, default=MEAL_SETS, help="set_XX/frame_*.jpg 가 있는 폴더")
    s.add_argument("--image-size", type=int, help="사진의 긴 변을 이 크기(px)로 줄여 넣음 (GPU 메모리가 모자랄 때)")
    llm_options(s, VLM_MODEL)
    s.set_defaults(quantize="none")

    s = sub.add_parser("vlm-describe-frames", help="사진 한 장씩 VLM 인식(v7) → 같은 음식 묶기 → 음식 목록 (JSON)")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--sets", type=Path, default=MEAL_SETS)
    s.add_argument("--min-support", type=int, default=2, help="음식을 남길 최소 사진 수")
    s.add_argument("--single-conf", type=float, help="한 장에서만 나왔어도 이 확신도 이상이면 남김")
    llm_options(s, VLM_MODEL)
    s.set_defaults(quantize="none")

    s = sub.add_parser("meal-merge", help="vlm-describe-frames 의 사진별 결과(.frames.json)에 다른 기준을 다시 적용")
    s.add_argument("--frames", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--min-support", type=int, default=2)
    s.add_argument("--single-conf", type=float)

    s = sub.add_parser("meal-filter", help="vlm-describe 결과에서 양념·소량·저확신 항목 제외")
    s.add_argument("--items", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--min-confidence", type=float, help="VLM confidence 가 이보다 낮은 항목 제외 (v8 권장 0.8)")

    s = sub.add_parser("meal-labels", help="사람 라벨 음식 이름 → 음식 목록 (매핑 단계만 평가하는 입력)")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--sets", type=Path, default=MEAL_SETS)

    s = sub.add_parser("meal-reference", help="예시 세트 meta.json 의 기존 파이프라인 결과 → 매핑 CSV")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--sets", type=Path, default=MEAL_SETS)

    s = sub.add_parser("meal-nutrients", help="매핑 + 그램 → 음식별·식사별 영양소")
    s.add_argument("--mapping", type=Path, required=True)
    s.add_argument("--items", type=Path, help="vlm-describe 결과 (그램). 매핑에 grams 열이 있으면 생략")
    s.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("vlm-judge", help="평가 전용 VLM 이 사진을 보고 매핑을 1~5점으로 채점")
    s.add_argument("mappings", type=Path, nargs="+")
    s.add_argument("--out-dir", type=Path, default=RESULTS / "meal" / "judge")
    s.add_argument("--sets", type=Path, default=MEAL_SETS)
    s.add_argument("--prompt", choices=sorted(VLM_JUDGE_PROMPTS), default="eaten",
                   help="eaten: 착용자가 먹은 음식인지까지 / present: 사진에 보이는 음식이면 됨")
    llm_options(s, VLM_JUDGE_MODEL)
    s.set_defaults(quantize="4bit")

    s = sub.add_parser("meal-eval", help="식사 매핑 평가: 블라인드 기준 목록 대비 인식(precision/recall) + 매핑 점수")
    s.add_argument("mappings", type=Path, nargs="+")
    s.add_argument("--out-dir", type=Path, default=RESULTS / "meal" / "eval")
    s.add_argument("--sets", type=Path, default=MEAL_SETS)
    llm_options(s, VLM_JUDGE_MODEL)
    s.set_defaults(quantize="4bit")

    s = sub.add_parser("meal-fast", help="식사 사진 → FNDDS 매핑 (현재 설정: v11 인식 + 점수 선택). 모델 상주, 단계별 시간 측정")
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--prompt", choices=sorted(VLM_PROMPTS), default="v11")
    s.add_argument("--top", type=int, default=40, help="음식마다 보여 줄 후보 수")
    s.add_argument("--select", choices=["vote", "batch", "score"], default="score",
                   help="vote: 음식마다 5회 다수결(생성) / batch: 식사 전체를 한 번에 생성 / score: 생성 없이 답 기호 확률로 고름")
    s.add_argument("--score-runs", type=int, default=3, help="score: 후보 순서를 섞어 확률을 평균할 횟수")
    s.add_argument("--no-stop-on-repeat", action="store_true", help="인식에서 반복이 시작돼도 생성을 끊지 않음")
    s.add_argument("--vote-batch", type=int, default=5, help="5회 다수결 중 한 번에 생성할 질문 수 (메모리가 모자라면 줄임)")
    s.add_argument("--min-confidence", type=float, default=0.8)
    s.add_argument("--items", type=Path, help="인식 결과를 주면 인식은 건너뜀 (선택 방식만 비교할 때)")
    s.add_argument("--sets", type=Path, default=MEAL_SETS)
    llm_options(s, VLM_MODEL)
    s.set_defaults(quantize="none")

    s = sub.add_parser("meal-gold-eval", help="참고 정답표(gold JSON)로 식사 매핑 채점 (GPU 불필요)")
    s.add_argument("mappings", type=Path, nargs="+")
    s.add_argument("--gold", type=Path, default=RESULTS / "meal" / "reference" / "gold_claude.json")
    s.add_argument("--out-dir", type=Path, default=RESULTS / "meal" / "gold_eval")

    s = sub.add_parser("meal-rubric-eval", help="블라인드 정답 규칙으로 식사 매핑 채점 (식사 단위 평균 + 95%% 구간)")
    s.add_argument("mappings", type=Path, nargs="+")
    s.add_argument("--rubric", type=Path, default=RESULTS / "meal" / "reference" / "gold_test_rubric.json")
    s.add_argument("--split", type=Path, default=RESULTS / "meal" / "reference" / "split.json")
    s.add_argument("--which", default="test")
    s.add_argument("--out-dir", type=Path, default=RESULTS / "meal" / "rubric_eval")

    s = sub.add_parser("evaluate", help="정답 매핑 없이 평가 → results/eval_report.json")
    s.add_argument("--mapping", type=Path, default=MAPPING)
    s.add_argument("--others", type=Path, nargs="*", default=[], help="일치율을 비교할 다른 매핑")
    s.add_argument("--out", type=Path, default=RESULTS / "eval_report.json")

    s = sub.add_parser("compare", help="두 매핑의 차이 목록")
    s.add_argument("--base", type=Path, required=True)
    s.add_argument("--new", type=Path, default=MAPPING)
    s.add_argument("--out", type=Path, default=RESULTS / "compare.csv")

    s = sub.add_parser("lookup", help="V-Nutri dish_id → 영양소")
    s.add_argument("dish_ids", nargs="+", help="V-Nutri dish_id (1~51)")
    s.add_argument("--nutrients", nargs="+", help="반환할 영양소 열 이름 (기본: 전체 65개)")
    s.add_argument("--json", action="store_true", help="JSON 으로 출력")
    s.add_argument("--mapping", type=Path, default=MAPPING, help="매핑 테이블 CSV")

    a = p.parse_args()
    if a.command == "prepare":
        prepare()
    elif a.command == "rewrite":
        rewrite(a.out, a.model, a.quantize, a.gpu, a.prompt)
    elif a.command == "retrieve":
        retrieve(a.out, a.model, a.k, a.per_head, a.rewrites, a.rerank, a.rerank_pool, a.keep_rrf, a.items)
    elif a.command == "llm-match":
        llm_match(a.out, a.model, a.top, a.runs, a.seed, a.quantize, a.gpu, a.rules, a.items, a.candidates, a.vlm,
                  a.none_policy)
    elif a.command == "llm-review":
        llm_review(a.selection, a.out, a.model, a.top, a.quantize, a.gpu, a.runs, a.seed, a.none_policy, a.rules,
                   a.items, a.candidates)
    elif a.command == "vlm-describe":
        vlm_describe(a.out, a.prompt, a.model, a.quantize, a.gpu, a.sets, a.image_size)
    elif a.command == "vlm-describe-frames":
        vlm_describe_frames(a.out, a.model, a.quantize, a.gpu, a.sets, a.min_support, a.single_conf)
    elif a.command == "meal-merge":
        meal_merge(a.frames, a.out, a.min_support, a.single_conf)
    elif a.command == "meal-filter":
        meal_filter(a.items, a.out, a.min_confidence)
    elif a.command == "meal-labels":
        meal_label_items(a.out, a.sets)
    elif a.command == "meal-reference":
        meal_reference(a.out, a.sets)
    elif a.command == "meal-nutrients":
        meal_nutrients(a.mapping, a.out, a.items)
    elif a.command == "vlm-judge":
        vlm_judge(a.mappings, a.out_dir, a.model, a.quantize, a.gpu, a.sets, a.prompt)
    elif a.command == "judge":
        judge(a.mappings, a.out_dir, a.model, a.quantize, a.gpu)
    elif a.command == "meal-eval":
        meal_eval(a.mappings, a.out_dir, a.model, a.quantize, a.gpu, a.sets)
    elif a.command == "meal-fast":
        meal_fast(a.out_dir, a.prompt, a.top, a.min_confidence, a.model, a.quantize, a.gpu, a.sets, a.items, a.select,
                  not a.no_stop_on_repeat, a.vote_batch, a.score_runs)
    elif a.command == "meal-gold-eval":
        meal_gold_eval(a.mappings, a.gold, a.out_dir)
    elif a.command == "meal-rubric-eval":
        meal_rubric_eval(a.mappings, a.rubric, a.split, a.out_dir, a.which)
    elif a.command == "evaluate":
        evaluate(a.mapping, a.others, a.out)
    elif a.command == "compare":
        compare(a.base, a.new, a.out)
    elif a.command == "lookup":
        print_lookup(a.dish_ids, a.nutrients, a.json, a.mapping)


if __name__ == "__main__":
    main()
