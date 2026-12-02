# Food_ID_matcher

[V-Nutri](https://github.com/K624-YCK/V-Nutri) 데이터셋의 음식 ID(`dish_id` 1~51)를 USDA [FNDDS](https://fdc.nal.usda.gov/) 음식 하나에 매칭하고, 그 음식의 영양소 65개(100g당)를 가져오는 도구입니다.

vision 모델이 사진을 V-Nutri 음식 ID로 분류하면, 이 저장소의 매핑 테이블로 해당 음식의 영양소를 조회할 수 있습니다.

```
vision 모델 → dish_id(예: 1) → results/vnutri_fndds_map.csv → FNDDS fdc_id → 영양소 65개 (100g당)
```

최종 매핑 테이블(`results/vnutri_fndds_map.csv`)은 저장소에 포함돼 있습니다. 그래서 **영양소 조회만 하려면 GPU가 필요 없습니다.** 1장의 데이터 준비만 하고 3장으로 넘어가면 됩니다. 매핑을 직접 다시 만들려면 2장의 절차를 따릅니다(GPU 필요, 약 1시간).

1. 설치와 데이터 준비
2. 매핑 만들기 (GPU, 선택)
3. 영양소 조회 (GPU 불필요)
9. **(실험 단계)** 식사 사진에서 바로 매칭: VLM이 사진을 보고 음식을 알아낸 뒤 같은 절차로 FNDDS에 매핑

---

## 1. 설치와 데이터 준비

### 요구 사항
| 항목 | 내용 |
|---|---|
| Python | 3.14에서 검증 |
| GPU | 매핑을 만들 때만 필요. **24GB 이상 1장** (RTX A5000에서 검증). 모델을 GPU 여러 장에 나눠 올리지 않습니다 (7장 참고) |
| 디스크 | 모델 약 180GB (처음 실행할 때 Hugging Face에서 자동으로 받음) |
| 기타 | `curl`, `unzip`, `sha256sum` (데이터 다운로드용) |

```bash
git clone https://github.com/YoungiJang/Food_ID_matcher.git && cd Food_ID_matcher

bash scripts/download_data.sh                 # 원본: FNDDS 약 25MB, V-Nutri CSV 2개 → data/raw/
python food_matcher.py prepare                # 가공 데이터 → data/ (표준 라이브러리만 사용, 1분 이내)

# 매핑을 다시 만들 때만 (2장)
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 사용하는 모델 (모두 로컬 실행, 별도 승인 불필요, API 비용 없음)
| 역할 | 모델 | 라이선스 | 크기 | GPU 메모리 |
|---|---|---|---|---|
| 검색 임베딩 | `BAAI/bge-m3` | MIT | 4.6GB | 약 3GB |
| 재순위화 | `BAAI/bge-reranker-v2-m3` | Apache-2.0 | 2.3GB | 약 2GB |
| 쿼리 재작성 | `Qwen/Qwen2.5-14B-Instruct` (8-bit) | Apache-2.0 | 29.6GB | 약 16GB |
| 선택 | `Qwen/Qwen2.5-32B-Instruct` (4-bit) | Apache-2.0 | 65.5GB | 약 20GB |
| 검토 | `microsoft/phi-4` (8-bit) | MIT | 29.3GB | 약 16GB |
| 평가 전용 심사 | `mistralai/Mistral-Small-24B-Instruct-2501` (4-bit) | Apache-2.0 | 47.2GB | 약 14GB |
| (9장) 사진 인식·선택 | `Qwen/Qwen3-VL-8B-Instruct` (bf16) | Apache-2.0 | 17GB | 약 19GB |
| (9장) 평가 전용 VLM 심사 | `mistralai/Mistral-Small-3.1-24B-Instruct-2503` (4-bit) | Apache-2.0 | 48GB | 약 16GB |

선택, 검토, 심사 모델은 일부러 **서로 다른 계열**로 골랐습니다. 같은 계열 모델끼리는 서로의 답을 후하게 평가하는 경향이 있기 때문입니다.

---

## 2. 매핑 만들기 (GPU 필요, 선택)

저장소에 포함된 매핑을 다시 만드는 절차이고, 현재 최고 설정입니다. 각 단계는 앞 단계의 결과 파일을 읽습니다. 실행하면 `results/vnutri_fndds_map.csv`를 덮어씁니다.
```bash
PY=.venv/bin/python
$PY food_matcher.py rewrite                       # 1. 레시피마다 FNDDS 식 영문 설명 생성 → data/query_rewrites.csv
$PY food_matcher.py retrieve -k 40 --rerank       # 2. 후보 40개 검색        → data/retrieval_candidates.csv
$PY food_matcher.py llm-match --top 40 --rules v2 \
    --model Qwen/Qwen2.5-32B-Instruct --quantize 4bit   # 3. 선택 (5회 다수결)  → results/vnutri_fndds_map_select.csv
$PY food_matcher.py llm-review --top 40 --rules v2 \
    --none-policy keep                            # 4. 검토, 최종 매핑 확정  → results/vnutri_fndds_map.csv
$PY food_matcher.py evaluate                      # 5. 지표 계산 (선택)      → results/eval_report.json
$PY food_matcher.py judge results/vnutri_fndds_map.csv   # 6. 심사 점수 (선택) → results/judge/
```
- 1단계 결과(`data/query_rewrites.csv`)는 저장소에 포함돼 있어서, 1단계는 건너뛰어도 됩니다.
- 모든 LLM은 greedy 디코딩이라, 같은 모델과 같은 입력이면 같은 결과가 나옵니다.
- 각 명령의 옵션은 `python food_matcher.py <명령> --help`로 볼 수 있습니다.

**Slurm 클러스터에서 실행할 때**는 위 명령을 GPU 1장짜리 작업으로 감싸면 됩니다.
```bash
sbatch --gres=gpu:1 --mem=64G --time=12:00:00 -o run-%j.out --wrap "cd $PWD && .venv/bin/python food_matcher.py llm-match --top 40 --model Qwen/Qwen2.5-32B-Instruct --quantize 4bit"
```
노드마다 홈 디렉터리가 따로라면, 저장소와 모델 캐시(`~/.cache/huggingface`)가 있는 노드를 `-w`로 고정하세요. 모델 파일이 약 200GB라 홈 디스크가 작다면 `export HF_HOME=/큰/디스크/hf_cache`로 캐시 위치를 바꾸세요.

### 자동 실험
`scripts/auto_experiment.py`는 지금까지 심사 점수가 가장 높은 실행의 설정에 변경 하나를 적용해 실행하고, 모든 실행을 다시 채점합니다. 기준이 될 실행이 필요하므로, 위 절차로 만든 결과를 먼저 `results/<이름>/`에 `config.json`과 함께 두고 한 번 채점해야 합니다.
```bash
.venv/bin/python scripts/auto_experiment.py v8 rerank=false      # 결과: results/v8/, 순위표: results/judge/leaderboard.md
```

---

## 3. 영양소 조회 (GPU 불필요)

```bash
python food_matcher.py lookup 1 8 --nutrients "Energy (KCAL)" "Protein (G)" "Total lipid (fat) (G)"
```

출력 예:
```
[1] Cacio e Pepe → Pasta, cooked (fdc_id 2708357, approx/low, per 100g)
    note: The candidate is basic cooked pasta without additional sauces or ingredients.
    Energy (KCAL): 157.0
    Protein (G): 5.76
    Total lipid (fat) (G): 0.92
[8] Pizza Dough → 매칭 없음 (none)
    ...
```

Python 코드에서 쓰려면:
```python
from food_matcher import NutrientLookup

lk = NutrientLookup()                    # 기본값: results/vnutri_fndds_map.csv
r = lk.lookup(1)                         # V-Nutri dish_id
r["fndds_description"], r["match_type"], r["confidence"], r["nutrients"]["Energy (KCAL)"]
```

- 영양소 열 이름 전체는 `data/fndds_nutrients.csv`의 첫 줄에 있습니다(65개).
- **모든 값은 100g당입니다.** 실제 섭취량을 구하려면 음식의 무게를 따로 곱해야 합니다.
- `match_type`이 `none`이면 매칭된 항목이 없어서 영양소가 `None`으로 나옵니다.
- `confidence`가 `low`인 항목은 근사 매칭이라 주의해서 써야 합니다.
- 다른 매핑 파일을 쓰려면 `--mapping <파일>` 또는 `NutrientLookup(mapping=...)`를 지정합니다.

---

## 4. 동작 방식

```
[오프라인, 처음 한 번]
V-Nutri 레시피 48종 (dish_id 51개)
 ① rewrite     LLM이 "Lentil curry with rice" 같은 FNDDS 식 일반 설명 생성
 ② retrieve    FNDDS 5,431개 중 후보 top-k
               - 임베딩(bge-m3): 쿼리(이름, 이름+식재료, 재작성 설명) × FNDDS 이름
               - 임베딩: 이름+식재료 × FNDDS 이름+구성 재료(input_food.csv)
               - 키워드(IDF) 순위
               → RRF로 합산, 같은 계열 변형은 최대 6개로 제한, 크로스 인코더로 재정렬
 ③ llm-match   선택 모델이 후보 순서를 섞어 5번 고르고 다수결. 득표율이 확신도
               (요리 종류 → 주재료 → 기름 사용 → 후보 압축 → 선택 순으로 생각하게 함)
 ④ llm-review  다른 계열 모델이 검토. 거부하면 정해진 규칙에 따라 교체하거나 확신도를 low로 낮춤
 → results/vnutri_fndds_map.csv

[온라인, 매번]
 lookup        dish_id → 매핑 테이블 → FNDDS 영양소
```

판단 규칙은 [docs/matching_rubric.md](docs/matching_rubric.md)에 있습니다(요리 종류 일치 > 주재료 > 조리 방식 > 일반 항목 우선 등). **매칭 과정에서는 V-Nutri 실측 영양값을 쓰지 않습니다.** 실측값은 평가에만 씁니다.

### 평가 (정답 매핑 없이)
- **심사 점수 (주 지표):** 평가 전용 모델(Mistral-Small-24B)이 요리 이름, 식재료, FNDDS 이름, 구성 재료만 보고 1~5점을 매깁니다. 매칭 방법이나 확신도는 보여 주지 않습니다. 매칭 없음은 1점으로 셉니다.
  - 5점: 같은 요리, 같은 주재료와 조리 방식
  - 4점: 같은 요리, 사소한 차이
  - 3점: 비슷한 요리이거나 주재료만 맞음
  - 2점: 관련은 있지만 다른 요리
  - 1점: 틀린 음식
- **실측 일관성 (보조 지표):** V-Nutri 실측값과 FNDDS의 단백질, 지방, 탄수화물 열량 비율 차이(L1, 낮을수록 좋음)입니다. V-Nutri에 무게가 없어서 비율만 비교합니다.
- `evaluate`는 확신도별 실측 일관성도 계산합니다. 확신도가 높을수록 거리가 작으면, 확신도를 믿을 수 있다는 뜻입니다.

---

## 5. 결과

개발할 때 실행한 결과입니다(48개 레시피, 심사 모델 Mistral-Small-24B). 결과 파일은 저장소에 포함하지 않습니다.

| 실행 | 설정 | 심사 평균 | 4점 이상 | 매칭 없음 |
|---|---|---|---|---|
| **v8 (2장의 설정, 최종)** | v7 + 판단 규칙 v2 (원재료 선택 금지, 조리 방식 일치) | **3.60** | 48% | 0 |
| v10 | v8 + 재순위화와 관계없이 RRF 상위 15개 유지 | 3.58 | 48% | 0 |
| v7 | v5 + 검토가 거부해도 근거 없으면 선택 유지 (`--none-policy keep`) | 3.58 | 48% | 0 |
| v9 | v8 + 쿼리 재작성을 32B, 설명 4개로 | 3.48 | 44% | 0 |
| v5 | Qwen-32B 선택 + phi-4 검토, 재순위화, 후보 40개 | 3.31 | 48% | 7 |
| v4 | 재순위화 없음 | 3.10 | 42% | 11 |
| baseline | Qwen-14B, 손으로 쓴 쿼리, 후보 30개 | 3.17 | 46% | 11 |
| reference/b_claude_code | (참고) 같은 후보에서 Claude Code가 판단 | 3.52 | 46% | 2 |
| reference/v0_manual | (참고) 수작업. 매칭할 때 실측 비율을 참고함 | 3.58 | 48% | 0 |

`reference`는 비교용입니다. 같은 검색 후보에서 Claude Code가 판단하거나 사람이 직접 고른 결과라서, 이 저장소의 코드로는 다시 만들 수 없습니다.

---

## 6. 폴더 구조

```
food_matcher.py          모든 명령 (prepare, rewrite, retrieve, llm-match, llm-review, evaluate, judge, compare, lookup,
                         9장의 vlm-describe, meal-filter, meal-labels, meal-nutrients, vlm-judge 등)
scripts/download_data.sh 원본 다운로드 (FNDDS는 SHA256 검증, V-Nutri는 커밋 고정)
scripts/auto_experiment.py  자동 실험 한 단계
docs/matching_rubric.md  매칭 판단 규칙
data/raw/                원본 (git에 올리지 않음)
data/                    가공 데이터 (query_rewrites.csv만 git에 포함)
results/                 실행 결과 (git에는 vnutri_fndds_map.csv만 포함)
  vnutri_fndds_map.csv   최종 매핑 (lookup 기본값)
  <run>/                 자동 실험의 실행별 결과: config.json, 후보, 선택, 최종 매핑, 평가
  judge/                 심사 점수 (실행별 csv, summary.json, leaderboard.md)
```

---

## 7. 한계와 주의 사항
- **값은 100g당입니다.** V-Nutri에는 무게 정보가 없어서, 접시 하나의 총 영양소는 무게를 따로 추정해야 합니다.
- **근사 매칭이 많습니다.** FNDDS는 미국 식단 기준이라, 인도·영국 가정식(Uttapam, Mangsho Bhuna 등)이나 복합 요리(French Fries and Beef Skewers)는 비슷한 항목으로 대체됩니다. `match_type`, `confidence`, `reason` 열을 함께 확인하세요.
- **평가 데이터가 48개뿐입니다.** 레시피 하나의 점수가 1점 바뀌면 평균이 약 0.02 바뀝니다. 심사 점수는 LLM의 판단이므로, 실행끼리 비교하는 상대 지표로 보는 게 맞습니다.
- **GPU 한 장만 씁니다.** 개발 서버에서는 GPU 간 직접 복사(P2P) 결과가 깨져서, `device_map="auto"`로 모델을 여러 장에 나누면 출력이 망가졌습니다. 48GB GPU라면 `--quantize none`으로 bf16을 쓸 수 있습니다.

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
- **모델:** 위 표의 각 라이선스를 따릅니다.
- **식사 사진 예시 세트 (9장):** EgoLife 데이터셋(1인칭 생활 영상, 연구용) 일부입니다. 연구·개발용으로만 쓰고 외부에 공개하지 않는 조건이라 **이 저장소에 포함하지 않습니다.** 받은 사람은 `data/raw/vlm_examples/`에 풀어 쓰고, 이 폴더는 git에서 제외됩니다.

---

## 9. 식사 사진에서 바로 매칭 (VLM, 실험 단계)

스마트글래스로 찍은 식사 사진 6장을 VLM이 보고 식사에 나온 음식 종류를 알아낸 뒤, 1~4장과 같은 검색·선택 절차로 FNDDS에 매핑합니다. 누가 먹었는지와 양(그램)은 다루지 않습니다. VLM이 찾은 음식 하나를 V-Nutri 레시피 하나처럼 다룹니다(키 `<세트>#<번호>`).

```
사진 6장 ─▶ ① vlm-describe   VLM(Qwen3-VL-8B)이 음식마다 이름·재료·조리법·FNDDS 식 설명·확신도를 JSON으로 (프롬프트 v8)
          ─▶ ② meal-filter    같은 이름의 반복, 양념(간장, 케첩 등), VLM 확신도 0.8 미만 항목 제외
          ─▶ ③ retrieve       ①의 이름·재료·설명으로 FNDDS 후보 40개 (2장과 같은 검색)
          ─▶ ④ llm-match --vlm  같은 VLM이 사진과 후보를 함께 보고 선택 (5회 다수결, 득표율 = confidence)
                               다수결이 "맞는 후보 없음"이면 표를 받은 후보 중 최다 득표, 없으면 검색 1위 (confidence low)
```
VLM 호출은 식사당 1번(①) + 음식마다 5번(④)입니다.

### 실행 (현재 설정, 24GB GPU 1장)
```bash
PY=.venv/bin/python; R=results/meal; VLM=Qwen/Qwen3-VL-8B-Instruct
$PY food_matcher.py vlm-describe --prompt v8 --out $R/foods_v8.json      # --sets 로 사진 폴더 지정 (기본 data/raw/vlm_examples/...)
$PY food_matcher.py meal-filter --items $R/foods_v8.json --min-confidence 0.8 --out $R/foods.json
$PY food_matcher.py retrieve --items $R/foods.json -k 40 --rerank --out $R/candidates.csv
$PY food_matcher.py llm-match --vlm --model $VLM --quantize none --items $R/foods.json --candidates $R/candidates.csv \
    --top 40 --rules v2 --none-policy keep --out $R/map.csv
# 평가: 참고 정답표로 채점 (GPU 불필요). 정답표에 없는 (세트, FNDDS 항목)은 "판정 필요"로 표시됨
$PY food_matcher.py meal-gold-eval $R/map.csv --gold $R/reference/gold_claude.json
```
사진 폴더 구조는 `set_XX_<이름>/frame_1.jpg … frame_6.jpg`와 `meta.json`(사람 라벨 `human_label_foods`)입니다.

### 평가 방법
정답 매핑이 없고 사람이 확인할 수 없어서, **Claude(Opus 5.5)가 사진 60장을 직접 보고 만든 참고 정답표**(`gold_claude.json`, 사진과 함께 비공개)로 채점합니다. 세트마다 음식 목록(필수 23개 + 불확실한 선택 항목)을 정하고, 실행들이 고른 (세트, FNDDS 항목) 217개를 하나씩 "어떤 음식에 해당하는지 + 1~5점" 또는 "사진에 없음"으로 판정했습니다.
- **정밀도:** 매핑된 음식 중 사진에 있는 음식의 비율 (없는 음식을 만들어 내면 낮아짐)
- **재현율:** 필수 음식 중 3점 이상의 FNDDS 항목으로 찾은 비율
- **매핑 점수:** 사진에 있는 음식으로 판정된 항목의 평균 점수

VLM 심사 모델(Mistral-Small-3.1, `vlm-judge`, `meal-eval`)로도 평가해 봤지만, 시스템 답에 끌려가거나(이름이 틀려도 매핑 항목이 사진 어딘가에 있으면 5점) 스스로 만든 정답표가 사람 라벨의 절반도 덮지 못해 기준으로 쓰지 않습니다.

### 실험 결과 (예시 10세트, 참고 정답표 기준)
| 실행 | 구성 | 음식 수 | 정밀도 | 재현율 | 매핑 점수 |
|---|---|---|---|---|---|
| 기존 파이프라인 | VLM 이름(v3) → 2장 절차 (Qwen-32B 선택 + phi-4 검토) | 17 | 1.00 | 0.56 | 3.77 |
| v4 / v5 | 착용자가 먹는 음식 + 그램, VLM 하나로 선택 | 18 / 19 | 1.00 | 0.65 / 0.70 | 3.83 / 3.95 |
| v4 + 32B 인식 | Qwen3-VL-32B 4-bit (512px) | 13 | 1.00 | 0.43 | 3.77 |
| v6 | 보이는 음식 전부 | 54 | 0.83 | 0.78 | 3.69 |
| v7 | 사진 한 장씩 인식 후 합치기 | 59 | 0.61 | 0.65 | 3.44 |
| v8 | 식사의 음식 종류 (양·그램·누가 먹는지 없음) | 70 | 0.80 | 0.83 | 3.59 |
| v8 + 확신도 0.8 | | 57 | 0.86 | 0.83 | 3.57 |
| **v8 + 확신도 0.8 + 중복 제외 (현재 설정)** | 위 실행 절차 | 42 | **0.93** | **0.83** | 3.77 |
| v9 + 확신도 0.8 + 중복 제외 | v8 + 음료·과자·디저트는 종류와 맛까지 | 36 | 0.83 | 0.78 | 3.70 |

- **짧은 목록과 긴 목록의 맞교환입니다.** v4·v5는 없는 음식이 없지만 필수 음식의 30% 이상을 놓치고, v8은 83%를 찾지만 없는 음식이 섞입니다. VLM 확신도 0.8 미만을 빼고(14→8개) 같은 이름의 반복을 빼면(8→3개) 재현율은 그대로입니다.
- **8B VLM은 목록이 길어지면 같은 항목을 반복합니다.** v8에서 "Instant noodles, spicy" 9번, "Bread, white, sliced" 8번이 나왔고, 지시를 더 길게 쓴 v9는 더 심했습니다. v9의 구체적인 이름은 일부 음료를 맞혔지만(오렌지 탄산음료) 전체로는 v8보다 낮았습니다.
- **모델 하나(VLM)로 선택해도 2개 모델 절차와 비슷합니다** (같은 v4 인식에서 매핑 점수 3.83 vs 3.76).
- **매핑은 이름이 구체적일수록 좋습니다.** v8은 v5보다 이름이 일반적이라 매핑 점수가 낮습니다. 사람 라벨 이름("drink", "soup")을 그대로 넣으면 재현율이 0.48에 그쳤습니다.
- **큰 인식 모델(32B 4-bit)과 사진 축소는 효과가 없었습니다.**
- 선택 단계의 득표율은 매핑 품질과 잘 맞습니다(득표율 0.8 이상 항목의 매핑 점수 4.04). 거르는 대신 결과의 confidence로 씁니다.

### 한계
- **정답표가 한 명(Claude)의 판단입니다.** 정체가 불분명한 음료와 작은 반찬은 틀렸을 수 있고, 저장소 코드로 다시 만들 수 없습니다.
- **평가 데이터가 10세트뿐입니다.** 확신도 기준 0.8도 이 10세트로 고른 값이라, 새 데이터에서 다시 확인해야 합니다.
- **새 실행이 정답표에 없는 FNDDS 항목을 고르면 판정을 추가해야 합니다.**
