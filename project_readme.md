# 우리집 식물집사

농사로·NCPMS·Grovia/ASPCA 식물 정보를 검색하는 Streamlit RAG 챗봇입니다. 식물 추천, 관리 질문, 병해·해충 증상 질문을 지원합니다.

## 시작하기

`project_t` 폴더에서 PowerShell을 열고 다음 순서로 준비하세요.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`.env`에 `OPENAI_API_KEY`, `TAVILY_API_KEY`가 있어야 합니다. 기존 키는 그대로 두고 필요한 경우 모델과 DB 경로만 수정하세요. API 키를 코드나 로그에 출력하지 않습니다.

새로 전처리한 CSV를 벡터 DB에 반영합니다. 이 과정은 임베딩 API 사용료가 발생할 수 있습니다. DB는 `chroma_db`에 생성합니다.

```powershell
python scripts/build_vector_db.py --rebuild
```

완료 후 앱을 실행합니다.

```powershell
streamlit run app.py
```

## 화면과 대화 기능

- 왼쪽에서 반려동물 동거, 채광, 관리 경험을 고르고 식물 추천을 받을 수 있습니다.
- 자주 묻는 질문 버튼은 입력칸에 텍스트만 넣지 않고 바로 질문을 실행합니다.
- 대화에 식물명이 있으면 FAQ 질문에 그 식물명을 자동으로 붙입니다. 새 대화라 식물명이 없으면 먼저 식물명을 물어봅니다.
- 대화 제목은 대화에서 자주 언급한 식물명을 기준으로 갱신됩니다.
- 대화는 질문·답변 한 세트로 최신 순서대로 보이고, 이전 답변의 출처·이미지도 대화 이력과 함께 로컬 JSON에 저장됩니다.
- 대화 시작 전 중앙에는 화분 캐릭터가 보이고, 첫 질문 후에는 숨겨집니다.

## RAG 흐름

```text
식물/병해/해충 CSV → OpenAI 임베딩 → ChromaDB(plants, pests, diseases)
질문 → LangGraph 의도 분류 → 관련 컬렉션 검색 → 유사도 근거 확인
  ├─ 근거 충분: 내부 자료로 답변 생성
  └─ 근거 부족: Tavily 외부 검색 후 검색 결과로 답변 생성
추천 이미지: CSV image_url 우선 → URL이 없으면 Tavily 이미지 검색
```

출처는 답변 아래 `[출처]` 접이식 상자에 표시합니다. 내부 자료는 식물 데이터의 출처명과 Grovia/ASPCA URL, 병해·해충 CSV의 `source_name`을 사용합니다. 외부 검색 답변은 검색 결과 제목과 URL을 표시합니다.

## 파일 구조

```text
project_t/
├─ app.py
├─ config.py, data_indexer.py, history_store.py, plant_images.py, rag_graph.py
├─ scripts/build_vector_db.py
├─ assets/plant_mascot.svg
├─ data/raw/                 # 전처리 CSV 3종
├─ data/user_chat_histories/ # 대화·출처·추천 이미지
└─ chroma_db/             # 새 로컬 벡터 DB
```

새 CSV로 다시 인덱싱할 때는 `--rebuild`를 사용합니다. 이 옵션은 현재 `CHROMA_DIR`의 세 컬렉션을 재생성합니다. 예전 대화와 `chroma_db` 데이터는 별도 보존됩니다.
