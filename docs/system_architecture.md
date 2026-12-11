# 시스템 아키텍처

## 목표

반려식물 추천·관리·병해충 질문에 세 종류의 내부 데이터로 먼저 답하고, 내부 근거가 부족할 때 자동으로 외부 검색을 추가합니다. 출처는 답변 본문과 분리해 접이식 상자에 표시합니다.

## 흐름

```mermaid
flowchart LR
  CSV[식물·해충·병해 CSV] --> BUILD[명시적 DB 구축 스크립트]
  BUILD --> EMB[OpenAI 임베딩]
  EMB --> CHROMA[(ChromaDB: plants / pests / diseases)]
  UI[Streamlit UI] --> GRAPH[LangGraph 의도 분류]
  GRAPH --> RET[관련 컬렉션 검색]
  CHROMA --> RET
  RET --> CHECK[유사도 및 근거 확인]
  CHECK -->|근거 충분| LLM[OpenAI Chat 모델]
  CHECK -->|근거 부족| WEB[Tavily 웹 검색] --> LLM
  LLM --> UI
  UI --> HISTORY[대화·출처·이미지 JSON 저장]
  REC[식물 추천] --> IMG{DB image_url 확인}
  IMG -->|있음| UI
  IMG -->|없음| TAVILY_IMG[Tavily 이미지 검색] --> UI
```

## 기술 구성

- Python 3.11 이상, Streamlit 1.68.0
- LangGraph: 질문 분류와 추천·관리·병해충 검색 흐름
- ChromaDB: `plants`, `pests`, `diseases` 컬렉션을 로컬 저장
- OpenAI `text-embedding-3-small`: 검색 질의와 CSV 문서 임베딩
- OpenAI `gpt-6-luna`: 답변 생성(`OPENAI_CHAT_MODEL`로 변경 가능)
- Tavily: 내부 검색 근거가 부족할 때 외부 웹 검색 및 추천 이미지 검색
- CSV 문자열 `None`은 빈 값으로 정리하고, 빈 `rag_context_chunk`는 인덱싱에서 제외

## 보안·운영

API 키는 `.env`에서 읽고 로그와 UI에 출력하지 않습니다. 앱 실행은 이미 생성된 DB만 읽으며 재임베딩은 `scripts/build_vector_db.py`를 별도로 실행할 때 진행합니다. 현재 프로젝트는 기존 `chroma_db`를 보존하고 신규 인덱스를 `chroma_db_v2`에 저장하도록 설정했습니다. 임베딩과 검색 API 사용에는 요금이 발생할 수 있습니다.
