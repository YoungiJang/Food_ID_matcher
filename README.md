# Food_ID_matcher

음식을 USDA [FNDDS](https://fdc.nal.usda.gov/)(Food and Nutrient Database for Dietary Studies)의 항목 하나에 매핑하고, 그 항목의 영양소 65개(100g당)를 가져오는 도구입니다. 두 가지 입력을 지원합니다.

| 입력 | 결과 | GPU |
|---|---|---|
| **[V-Nutri](https://github.com/K624-YCK/V-Nutri) 음식 ID** (`dish_id` 1~51) | 저장소에 포함된 매핑 표로 FNDDS 항목과 영양소를 바로 조회 | 불필요 |
| **식사 사진 6장** (스마트글래스) | VLM이 식사에 나온 음식을 찾아 음식마다 FNDDS 항목에 매핑 | 24GB 1장 |

1. 설치와 데이터 준비
2. V-Nutri 음식 ID → 영양소
3. 식사 사진 → FNDDS
4. 동작 방식
5. 성능
6. 폴더 구조
7. 한계와 주의 사항
8. 데이터 출처와 라이선스

---

## 1. 설치와 데이터 준비

| 항목 | 내용 |
|---|---|
| Python | 3.14에서 검증 |
| GPU | 식사 사진 매핑과 V-Nutri 매핑을 다시 만들 때만 필요. **24GB 1장** (RTX A5000에서 검증) |
| 기타 | `curl`, `unzip`, `sha256sum` (데이터 다운로드용) |

```bash
git clone https://github.com/YoungiJang/Food_ID_matcher.git && cd Food_ID_matcher

bash scripts/download_data.sh                 # 원본: FNDDS 약 25MB, V-Nutri CSV 2개 → data/raw/
python food_matcher.py prepare                # 가공 데이터 → data/ (표준 라이브러리만 사용, 1분 이내)

# GPU를 쓰는 기능(3장, 2장의 매핑 다시 만들기)을 쓸 때만
python -m venv .venv
.venv/bin/pip install -r requirements.txt
export HF_HOME=<모델 캐시 위치>               # 모델은 처음 실행할 때 Hugging Face에서 자동으로 받음
```

### 사용하는 모델 (모두 로컬 실행, API 비용 없음)
| 기능 | 역할 | 모델 | 라이선스 | 크기 |
|---|---|---|---|---|
| 공통 | 검색 임베딩 | `BAAI/bge-m3` | MIT | 4.6GB |
| 공통 | 재순위화 | `BAAI/bge-reranker-v2-m3` | Apache-2.0 | 2.3GB |
| 식사 사진 | 인식과 선택 | `Qwen/Qwen3-VL-8B-Instruct` (bf16) | Apache-2.0 | 17GB |
| V-Nutri 매핑 | 선택 | `Qwen/Qwen2.5-32B-Instruct` (4-bit) | Apache-2.0 | 65.5GB |
| V-Nutri 매핑 | 검토 | `microsoft/phi-4` (8-bit) | MIT | 29.3GB |

V-Nutri 매핑 모델은 매핑 표를 다시 만들 때만 필요합니다.

---

## 2. V-Nutri 음식 ID → 영양소 (GPU 불필요)

매핑 표(`results/vnutri_fndds_map.csv`)가 저장소에 포함돼 있어서, 1장의 데이터 준비만 하면 바로 조회할 수 있습니다.

```bash
python food_matcher.py lookup 1 8 --nutrients "Energy (KCAL)" "Protein (G)" "Total lipid (fat) (G)"
```
```
[1] Cacio e Pepe → Pasta, cooked (fdc_id 2708357, approx/low, per 100g)
    note: The candidate is basic cooked pasta without additional sauces or ingredients.
    Energy (KCAL): 157.0
    Protein (G): 5.76
    Total lipid (fat) (G): 0.92
```

Python 코드에서 쓰려면:
```python
from food_matcher import NutrientLookup

lk = NutrientLookup()                    # 기본값: results/vnutri_fndds_map.csv
r = lk.lookup(1)                         # V-Nutri dish_id
r["fndds_description"], r["match_type"], r["confidence"], r["nutrients"]["Energy (KCAL)"]
```
- 영양소 열 이름 전체는 `data/fndds_nutrients.csv`의 첫 줄에 있습니다(65개).
- `confidence`가 `low`인 항목은 근사 매칭이라 주의해서 써야 합니다.

### 매핑 표를 다시 만들 때 (GPU, 약 1시간)
```bash
PY=.venv/bin/python
$PY food_matcher.py retrieve -k 40 --rerank                                         # 후보 40개 검색
$PY food_matcher.py llm-match --top 40 --rules v2 --model Qwen/Qwen2.5-32B-Instruct --quantize 4bit   # 선택 (5회 다수결)
$PY food_matcher.py llm-review --top 40 --rules v2 --none-policy keep                # 검토 → results/vnutri_fndds_map.csv
```
검색 쿼리로 쓰는 레시피별 설명(`data/query_rewrites.csv`)은 저장소에 포함돼 있습니다.

---

## 3. 식사 사진 → FNDDS (GPU 24GB 1장)

```bash
.venv/bin/python food_matcher.py meal-fast --sets <사진 폴더> --out-dir results/meal/run
```
- **입력:** `<사진 폴더>` 아래에 식사마다 `set_<이름>/frame_1.jpg … frame_6.jpg` (768×768, 시간 순)
- **출력:**
  - `run/map.csv`: 음식마다 `recipe_key`(`<세트>#<번호>`), `recipe_name`(VLM이 붙인 이름), `fdc_id`, `fndds_description`, `confidence`(high / medium / low), `vote_share`(선택 확률)
  - `run/foods.json`: 인식 결과(남은 항목과 뺀 항목)
  - `run/timing.csv`: 식사별 단계 시간
- **영양소:** `map.csv`의 `fdc_id`로 `data/fndds_nutrients.csv`(100g당 65개)를 조회합니다.
- 모델은 한 번만 올려 두고 폴더 안의 식사를 연속으로 처리합니다. 식사당 평균 약 16초입니다.

Slurm에서는 GPU 1장짜리 작업으로 감싸 실행합니다.
```bash
sbatch --gres=gpu:1 --mem=64G --wrap "cd $PWD && .venv/bin/python food_matcher.py meal-fast --sets <사진 폴더> --out-dir results/meal/run"
```

---

## 4. 동작 방식

### 식사 사진 → FNDDS (`meal-fast`)
```
사진 6장 ─▶ ① 인식   VLM(Qwen3-VL-8B)이 식사에 뚜렷이 보이는 음식·음료를 최대 10개 JSON으로 생성
                      음식마다 구체적인 이름, 주재료(3개까지), 조리법, FNDDS 식 설명 1개, 확신도
          ─▶ ② 정리   같은 이름의 반복, 양념(간장·케첩 등), 확신도 0.8 미만 항목 제외
          ─▶ ③ 검색   음식마다 FNDDS 5,431개 중 후보 40개 (아래 V-Nutri와 같은 검색)
          ─▶ ④ 선택   같은 VLM에게 사진과 후보 40개(기호 A~Z, a~z)를 보여 주고 답 기호의 확률을 읽음 (생성 없음)
                      후보 순서를 섞어 3번 읽고 평균 → 가장 높은 후보. 평균 확률 0.8↑ high, 0.6↑ medium, 그 외 low
```
- 모델과 FNDDS 임베딩(`data/fndds_embeddings.pt`)은 한 번만 준비합니다.
- ④는 사진 6장까지의 계산(KV 캐시)을 한 식사에서 한 번만 하고, 음식마다 후보 목록 부분만 새로 계산합니다.
- 누가 먹었는지와 양(그램)은 다루지 않습니다.

### V-Nutri 음식 ID → FNDDS (매핑 표)
```
V-Nutri 레시피 48종
 ① 검색   임베딩(bge-m3): 레시피 이름, 이름+식재료, FNDDS 식 설명 × FNDDS 이름 / 이름+식재료 × FNDDS 이름+구성 재료
          + 키워드(IDF) 순위 → RRF로 합산 → 같은 계열 변형은 최대 6개 → 크로스 인코더로 재정렬 → 후보 40개
 ② 선택   Qwen2.5-32B가 후보 순서를 섞어 5번 고르고 다수결. 득표율이 확신도
 ③ 검토   phi-4가 검토. 다른 후보를 제안하면 선택 단계에서 표를 받은 경우에만 교체, 확신도는 low
 → results/vnutri_fndds_map.csv
```
판단 규칙(요리 종류 일치 > 주재료 > 조리 방식 > 일반 항목 우선 등)은 [docs/matching_rubric.md](docs/matching_rubric.md)에 있습니다. 매칭 과정에서는 V-Nutri 실측 영양값을 쓰지 않습니다.

---

## 5. 성능

| 기능 | 평가 데이터 | 결과 |
|---|---|---|
| 식사 사진 → FNDDS | 설정을 정하는 데 쓰지 않은 식사 19번 (사진 세트 39개) | 재현율 **0.60** (95% 구간 0.45~0.75), 정밀도 **0.63** (0.52~0.75), 매핑 점수 **3.71 / 5**, 식사당 **16.4초** (인식 10.4초, 검색 0.4초, 선택 5.6초) |
| V-Nutri 음식 ID → FNDDS | 레시피 48종 | 매핑 점수 **3.60 / 5**, 4점 이상 48%, 매칭 없음 0개 |

- **재현율:** 사진에 분명히 보이는 음식 중, 맞는 FNDDS 항목(3점 이상)으로 찾은 비율
- **정밀도:** 매핑한 음식 중 실제로 사진에 있는 음식의 비율
- **매핑 점수 (1~5):** 5 = 같은 음식·주재료·조리법, 4 = 사소한 차이, 3 = 비슷한 종류이거나 주재료만 맞음, 2 = 관련은 있지만 다른 음식, 1 = 틀린 음식
- 식사 사진의 정답은 결과를 보기 전에 사진만 보고 정한 음식 목록과 판정 규칙입니다. V-Nutri 매핑 점수는 별도의 평가 전용 모델(Mistral-Small-24B)이 매겼습니다.

---

## 6. 폴더 구조

```
food_matcher.py          모든 명령 (prepare, lookup, meal-fast, retrieve, llm-match, llm-review 등)
scripts/download_data.sh 원본 다운로드 (FNDDS는 SHA256 검증, V-Nutri는 커밋 고정)
docs/matching_rubric.md  매칭 판단 규칙
data/raw/                원본 (git에 올리지 않음)
data/                    가공 데이터 (query_rewrites.csv만 git에 포함)
results/                 실행 결과 (git에는 vnutri_fndds_map.csv만 포함)
  vnutri_fndds_map.csv   V-Nutri 최종 매핑 표 (lookup 기본값)
```

---

## 7. 한계와 주의 사항
- **값은 100g당입니다.** 섭취량은 계산하지 않습니다.
- **FNDDS는 미국 식단 기준입니다.** FNDDS에 없는 음식(중국·한국 가정식, 인도·영국 가정식 등)은 가장 비슷한 항목으로 대체됩니다. `confidence`가 low인 항목은 확인이 필요합니다.
- **식사 사진에서는 사진에 없는 음식이 섞일 수 있습니다.** 반찬이 많은 식탁이나 매장 안 장면에서 특히 그렇습니다.
- **식사 사진 조건:** 768×768 사진 6장 기준으로 확인했습니다. 사진 수나 크기를 늘리면 GPU 메모리(24GB)가 부족할 수 있습니다.
- **GPU 한 장만 씁니다.** 개발 서버에서는 GPU 간 직접 복사(P2P) 결과가 깨져서, 모델을 여러 장에 나누지 않습니다.

---

## 8. 데이터 출처와 라이선스
- **USDA FoodData Central, FNDDS (Survey Foods, 2024-10-31):** 미국 정부 저작물(public domain). `scripts/download_data.sh`로 받습니다.
- **V-Nutri (HD-EPIC for V-Nutri):** V-Nutri Annotation Data License. 비상업적 이용만 허용하고, 결과를 공개할 때 논문 인용이 필수입니다. 원본은 이 저장소에 포함하지 않고 다운로드 스크립트로 받습니다. 저장소의 `data/query_rewrites.csv`에는 레시피 키가 들어 있습니다.
  ```bibtex
  @InProceedings{Yue_2026_CVPR,
    author    = {Yue, Chengkun and Xu, Chuanzhi and He, Jiangpeng},
    title     = {V-Nutri: Dish-Level Nutrition Estimation from Egocentric Cooking Videos},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    year      = {2026}
  }
  ```
  V-Nutri의 바탕이 된 HD-EPIC(Perrett et al., CVPR 2025)도 함께 인용하세요.
- **식사 사진:** 개발에 쓴 예시 사진(EgoLife 데이터셋 일부)은 연구·개발용 비공개 데이터라 이 저장소에 포함하지 않습니다.
- **모델:** 1장 표의 각 라이선스를 따릅니다.
