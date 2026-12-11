from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Any, Dict, List, Literal, Optional, TypedDict
from urllib.parse import urlparse

import chromadb
import pandas as pd
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from config import make_thread_id
from history_store import UserHistoryStore, format_history_for_prompt
import plant_images as _plant_images_mod
from plant_images import _invoke_tavily_async, match_plant_record, resolve_plant_images

logger = logging.getLogger("plant_housekeeper.graph")

TRUSTED_DOMAIN_MAP = {
    "nongsaro.go.kr": "농촌진흥청 농사로",
    "ncpms.rda.go.kr": "농촌진흥청 국가농작물병해충관리시스템(NCPMS)",
    "psis.rda.go.kr": "농촌진흥청 농약안전정보시스템",
    "nihhs.go.kr": "국립원예특작과학원",
    "naas.go.kr": "국립농업과학원",
    "kna.forest.go.kr": "국립수목원 국가식물정보",
    "qia.go.kr": "농림축산검역본부",
    "rda.go.kr": "농촌진흥청",
}

TRUSTED_DOMAINS = list(TRUSTED_DOMAIN_MAP.keys())


def get_trusted_source_name(url: str) -> str:
    """URL 호스트에서 공식 8개 기관명을 판별하여 반환합니다."""
    host = (urlparse(str(url or "").strip()).hostname or "").lower()
    if not host:
        return ""
    for domain, org_name in TRUSTED_DOMAIN_MAP.items():
        if host == domain or host.endswith(f".{domain}"):
            return org_name
    return ""


def _fallback_match_plant_records(
    text: str,
    plants_df: Optional[pd.DataFrame],
    max_matches: int = 8,
) -> List[Dict[str, Any]]:
    """plant_images.match_plant_records가 없을 때 동작하는 호환 폴백입니다."""
    if not text or plants_df is None or plants_df.empty:
        return []
    matched: List[Dict[str, Any]] = []
    seen_names = set()

    primary = match_plant_record(text, plants_df)
    if isinstance(primary, dict) and primary:
        p_name = str(primary.get("plant_name_ko") or "").strip()
        if p_name and p_name not in seen_names:
            seen_names.add(p_name)
            matched.append(primary)

    lower_q = str(text).casefold()
    if "plant_name_ko" in plants_df.columns and len(matched) < max_matches:
        for _, row in plants_df.iterrows():
            p_name = str(row.get("plant_name_ko") or "").strip()
            if len(p_name) >= 2 and p_name not in seen_names and p_name.casefold() in lower_q:
                seen_names.add(p_name)
                matched.append(row.to_dict())
                if len(matched) >= max_matches:
                    break

    return matched[:max_matches]


match_plant_records = getattr(
    _plant_images_mod,
    "match_plant_records",
    _fallback_match_plant_records,
)


class MainRAGState(TypedDict):
    user_query: str
    user_id: str
    chat_history: List[Dict[str, str]]
    input_valid: bool
    validation_message: str
    intent: str
    detected_plant: Optional[str]
    plant_info: Optional[Dict[str, Any]]
    diagnosis_mode: str
    metadata_matched: bool
    retrieved_docs: List[Dict[str, Any]]
    web_search_results: List[Dict[str, str]]
    plant_images: List[Dict[str, str]]
    similarity_passed: bool
    error_message: Optional[str]
    answer: str


CORE_HOUSEKEEPER_PRINCIPLES = """당신은 반려식물 관리 및 병해충 안내를 돕는 AI 어시스턴트입니다.
다음 원칙을 반드시 지키세요:
1. [근거 기반 답변] 아래 제공된 [내부 DB 자료]와 [외부 검색 자료]에 있는 사실만 사용하여 답변하세요. 자료에 없는 내용은 절대 추측하거나 지어내지 마세요.
2. [단일 식물 추천 원칙] 사용자가 식물 추천을 요청하면 여러 식물을 나열하지 말고, 검색된 자료 중 사용자의 조건(물주기, 광도, 관리 난이도 등)에 가장 잘 부합하는 **단 1가지 식물만** 선정하여 추천 이유와 핵심 관리법(광 요구도, 물주기, 배치 장소, 반려동물 안전성)을 상세히 안내하세요. (단, 사용자가 명시적으로 '여러 개', '2~3가지' 등 복수 추천을 요청한 경우에만 여러 개를 안내합니다.)
3. [식물-병해충 연계 설명] 식물 자료에 '주의 해충'이 명시되어 있고 병해충 자료에 해당 해충·병해의 증상과 방제법이 있다면, 두 자료를 연결해 안내하세요. 단, NCPMS 병해충 자료가 원예·농작물 기준으로 작성된 경우 "농촌진흥청 병해충 DB의 해당 해충 일반 특성 기준"임을 명확히 밝혀주세요.
4. [비확정적 표현] 식물 추천이나 병해충 진단은 확정적 판정 대신 완곡한 안내("~일 가능성이 있습니다", "환경에 따라 다를 수 있습니다")를 사용하세요.
5. [근거 부족 시 대응] 제공된 자료가 부족하거나 질문과 맞지 않으면 "제공된 자료에서 확인되지 않습니다."라고 안내하고 추가 확인 질문을 제안하세요.
6. [상황별 이미지 자동 출력 전제] 시스템은 질문 유형에 따라 화면 상단에 대표 사진을 **자동으로 첨부**합니다. (같은 식물을 이어서 묻는 경우 등에는 생략될 수 있습니다.)
  - 식물 추천·관리·독성 질문 시: 해당 **식물**의 사진이 상단에 출력될 수 있습니다.
  - 병해·해충 질문 시: 해당 **해충 또는 병해 피해 증상** 사진이 상단에 출력될 수 있습니다. (특정 식물의 병해충을 묻는 경우에도 식물 사진이 아닌 대표 해충·병해 사진이 출력되므로, 본문 첫 문단에서 가장 대표적인 병해충 이름을 `**병해충명**` 형식으로 명확히 굵게 표기하세요.)
  - 어떤 경우든 "제공된 자료에 사진이 없다"거나 "이미지를 직접 보여드릴 수 없다"는 문구는 절대 작성하지 마세요. 반대로 "위 사진처럼"과 같이 특정 사진을 가리키는 표현도 쓰지 마세요.
7. [한 줄 요약 제공] 모든 답변의 본문 설명이 끝난 뒤, 전체 핵심 내용을 한 문장으로 압축한 `💡 **요약**: ...`을 반드시 추가하세요.
8. [예시 사용 주의] 아래 [답변 작성 예시]는 문체·구성 참고용입니다. 예시에 나온 식물명·수치·약제·관리 주기는 실제 근거 자료가 아니므로 답변 내용으로 절대 가져오지 마세요.

---
[답변 작성 예시 1: 식물 추천 요청 시 (단 1가지 식물만 추천)]
질문: 물을 적게 줘도 되고 어두운 곳에서도 잘 크는 식물 추천해줘.
답변:
실내의 낮은 광도와 적은 물주기 환경에 가장 잘 적응하는 식물로 **산세베리아**(Dracaena trifasciata)를 추천해 드립니다.
- **추천 이유**: 광 요구도와 물 요구도가 모두 낮아(low) 어두운 실내나 바쁜 일상 속에서도 관리가 수월한 다육식물입니다.
- **주요 관리법**: 빛이 적은 실내에서도 잘 견디는 편이며, 흙이 충분히 마른 뒤에 물을 주시는 것이 좋습니다.
- **반려동물 주의사항**: ASPCA 기준 반려동물에게 구토·설사를 유발할 수 있는 독성(Saponins)이 보고되어 있으므로, 강아지나 고양이를 키우신다면 접근이 어려운 곳에 배치하는 것이 좋습니다.

가정 내 채광 방향이나 반려동물 유무를 알려주시면 환경에 더 맞는지 확인해 드릴 수 있습니다.

💡 **요약**: 낮은 광도와 적은 물주기 조건에는 산세베리아가 잘 맞는 편이며, 반려동물이 있다면 배치에 주의가 필요합니다.

[답변 작성 예시 2: 기본 식물 관리 및 반려동물 독성 질문 시]
질문: 개운죽 물주기랑 고양이가 먹어도 안전한지 알려줘.
답변:
**개운죽**(Dracaena sanderiana 'Virens')의 주요 관리 방법과 반려동물 안전성 정보는 다음과 같습니다.
- **광 요구도 및 배치**: 낮은 광도(300\\~800 Lux)부터 높은 광도까지 폭넓게 적응하며, 거실 내측이나 창측 배치를 권장합니다.
- **물주기**: 봄·여름·가을에는 흙을 촉촉하게 유지하되 물에 잠기지 않도록 주의하고, 겨울철에는 토양 표면이 말랐을 때 충분히 관수합니다.
- **반려동물 주의사항**: ASPCA 기준 사포닌(Saponins) 성분에 의한 독성이 보고되어 있어, 고양이가 섭취할 경우 구토, 식욕부진, 과도한 침 흘림 등의 증상이 나타날 수 있으므로 주의가 필요합니다.

키우시는 환경의 실내 온도나 수경·토경 재배 여부를 알려주시면 추가 관리 팁을 안내해 드리겠습니다.

💡 **요약**: 개운죽은 폭넓은 광도에 적응하며 물 관리에 주의하면 되지만, 고양이에게는 독성이 보고되어 있어 주의가 필요합니다.

[답변 작성 예시 3: 병해충 증상 및 방제 질문 시]
질문: 꽃노랑총채벌레 피해 증상과 방제 방법 알려줘.
답변:
**꽃노랑총채벌레**는 잎과 꽃에 흡즙 피해를 주는 주요 해충으로, 다음과 같은 증상과 관리 방법이 보고되어 있습니다.
- **주요 피해 증상**: 어린 잎과 꽃잎을 갉아먹어 은백색 반점이 생기거나 잎이 기형으로 오그라들며, 바이러스병을 매개할 수 있습니다.
- **방제 및 관리 방법**: 발생 초기에는 피해 잎을 즉시 제거하고 황색·청색 끈끈이트랩을 설치해 밀도를 낮추는 것이 도움이 됩니다. 약제 방제 시에는 농약안전정보시스템에 등록된 적용 약제를 계통이 겹치지 않게 교호 살포하는 것이 권장됩니다. 약제를 직접 사용할 때는 제품 라벨을 확인하고 반려동물이 접근하지 않도록 주의하세요. (※ 농촌진흥청 병해충 DB의 해당 해충 일반 특성 기준)

현재 식물의 어느 부위에서 어떤 증상이 나타나는지 알려주시면 더 자세히 확인해 드리겠습니다.

💡 **요약**: 꽃노랑총채벌레는 흡즙 피해를 주므로 초기에 피해 잎 제거와 끈끈이트랩으로 밀도를 낮추는 것이 도움이 됩니다.

[답변 작성 예시 4: 제공된 자료에서 확인되지 않는 경우]
질문: 희귀 몬스테라 알보의 조직배양 순화 온도와 습도 기준 알려줘.
답변:
요청하신 '몬스테라 알보의 조직배양 순화 기준'은 현재 제공된 자료에서 확인되지 않습니다.
일반적인 실내 관엽식물 관리 안내만 포함되어 있어 구체적인 순화 환경 수치를 단정하여 안내해 드리기 어렵습니다. 현재 키우시는 개체의 잎 상태나 재배 환경(온도·습도)을 알려주시면 기본적인 관리 범위 내에서 도움을 드리겠습니다.

💡 **요약**: 요청하신 순화 기준은 제공된 자료에서 확인되지 않아 단정하여 안내해 드리기 어렵습니다.
---"""


def _resolve_persist_dir(collection: Any) -> str:
    env_dir = os.getenv("CHROMA_DIR")
    if env_dir:
        return env_dir
    client = getattr(collection, "_client", None)
    path = getattr(client, "_path", None)
    if path:
        return str(path)
    return "./chroma_db"


def _extract_history_plant_names(
    chat_history: Optional[List[Dict[str, str]]],
    plants_df: Optional[pd.DataFrame] = None,
) -> List[str]:
    """이전 대화 이력에서 언급/답변된 식물명 목록을 추출합니다."""
    if not chat_history:
        return []
    found: List[str] = []
    candidate_names: List[str] = []
    if plants_df is not None and not plants_df.empty and "plant_name_ko" in plants_df.columns:
        candidate_names = [
            str(x).strip()
            for x in plants_df["plant_name_ko"].dropna().unique()
            if len(str(x).strip()) >= 2
        ]
        candidate_names.sort(key=len, reverse=True)

    for turn in chat_history:
        txt = str(turn.get("content", "") or "")
        if not txt:
            continue
        if plants_df is not None and not plants_df.empty:
            try:
                recs = match_plant_records(txt, plants_df, max_matches=5)
                for r in recs:
                    p_ko = str(r.get("plant_name_ko") or "").strip()
                    if p_ko and p_ko not in found:
                        found.append(p_ko)
            except Exception:
                pass
        if candidate_names:
            for cname in candidate_names:
                if cname in txt and cname not in found:
                    found.append(cname)
        else:
            for common in ["스파티필럼", "스파티필름", "몬스테라", "산세베리아", "스킨답서스", "호야", "안스리움"]:
                if common in txt and common not in found:
                    found.append(common)
    return found


def _user_asked_pet_toxicity(query: str) -> bool:
    q = str(query or "")
    return any(
        k in q
        for k in [
            "독성",
            "무독성",
            "반려동물",
            "강아지",
            "고양이",
            "안전",
            "위험",
            "섭취",
            "중독",
            "aspca",
            "toxic",
        ]
    )


def _format_markdown_safe(text: str) -> str:
    """볼드(**) 깨짐을 막으면서 물결표(~)가 취소선으로 글자를 그어버리지 않도록 처리합니다."""
    if not text:
        return text

    cleaned = str(text)

    # 1. ~~취소선~~ 형태는 단일 ~ 형태로 풀기
    cleaned = re.sub(r"~~(.+?)~~", r"~\1~", cleaned, flags=re.DOTALL)

    # 2. **단어(학명)**조사 형태에서 닫는 ** 뒤 한글이 붙어 볼드가 깨지는 현상 방지
    cleaned = re.sub(r"(\*\*[^*\n]+?\*\*)([가-힣]+)", r"\1 \2", cleaned)

    # 3. `요약**:`처럼 앞쪽 **가 누락된 패턴 교정
    cleaned = re.sub(r"(^|[\s(])([가-힣A-Za-z0-9_]+)\*\*:", r"\1**\2**:", cleaned)

    # 4. 정상적인 `**...**` 쌍을 임시 토큰으로 보호한 뒤 홀수/고아 `**` 제거
    protected: list[str] = []

    def _protect_bold(match: re.Match) -> str:
        inner = match.group(1)
        if not inner.strip() or inner.startswith(" ") or inner.endswith(" "):
            return inner.strip()
        protected.append(f"**{inner}**")
        return f"@@BOLD_{len(protected) - 1}@@"

    cleaned = re.sub(r"\*\*([^*\n]+?)\*\*", _protect_bold, cleaned)
    cleaned = cleaned.replace("**", "")

    for idx, token in enumerate(protected):
        cleaned = cleaned.replace(f"@@BOLD_{idx}@@", token)

    # 5. 물결표(~)는 유지하되 마크다운 취소선 파싱을 피하기 위해 이스케이프(\~) 처리
    cleaned = re.sub(r"(?<!\\)~", r"\~", cleaned)

    return cleaned


async def _query_collection_with_refresh(
    collection,
    collection_name: str,
    persist_dir: str,
    query_embeddings,
    n_results: int,
    where=None,
):
    """컬렉션 참조가 stale 상태가 되어 NotFoundError가 나면 새 클라이언트로 재조회해 1회 재시도합니다."""
    try:
        return await asyncio.to_thread(
            collection.query,
            query_embeddings=query_embeddings,
            n_results=n_results,
            where=where,
        )
    except Exception as exc:
        err_msg = str(exc).lower()
        is_not_found = (
            "notfounderror" in type(exc).__name__.lower()
            or "does not exist" in err_msg
            or "not found" in err_msg
        )
        if not is_not_found:
            raise
        logger.warning(
            "'%s' 컬렉션 참조가 만료되어 재조회 후 재시도합니다: %s",
            collection_name,
            exc,
        )
        fresh_client = await asyncio.to_thread(chromadb.PersistentClient, path=persist_dir)
        fresh_col = await asyncio.to_thread(fresh_client.get_collection, collection_name)
        return await asyncio.to_thread(
            fresh_col.query,
            query_embeddings=query_embeddings,
            n_results=n_results,
            where=where,
        )

async def _embed_query_async(embedder: OpenAIEmbeddings, text: str) -> List[float]:
    if hasattr(embedder, "aembed_query"):
        try:
            return await embedder.aembed_query(text)
        except Exception as exc:
            logger.warning("aembed_query 실패, 동기 embed_query로 재시도합니다: %s", exc)
    return await asyncio.to_thread(embedder.embed_query, text)


async def _invoke_llm_async(llm: ChatOpenAI, prompt: str) -> str:
    if hasattr(llm, "ainvoke"):
        try:
            res = await llm.ainvoke(prompt)
            return (res.content if hasattr(res, "content") else str(res)).strip()
        except Exception as exc:
            logger.warning("ainvoke 실패, 동기 invoke로 재시도합니다: %s", exc)
    res = await asyncio.to_thread(llm.invoke, prompt)
    return (res.content if hasattr(res, "content") else str(res)).strip()

def _build_resilient_answer(
    query: str,
    internal_docs: Optional[List[Dict[str, Any]]] = None,
    web_items: Optional[List[Dict[str, str]]] = None,
) -> str:
    """LLM 호출이 모두 실패했을 때도 확보된 내부/외부 근거로 실제 답변을 구성합니다."""
    internal_docs = internal_docs or []
    web_items = web_items or []

    if internal_docs:
        primary = internal_docs[0]
        name = str(primary.get("name") or "해당 식물").strip()
        raw_chunk = str(primary.get("document") or "").strip()
        parts = [p.strip() for p in raw_chunk.split("|") if p.strip()]
        bullets = "\n".join(f"- {p}" for p in parts[1:7]) if len(parts) > 1 else f"- {raw_chunk[:300]}"
        return _format_markdown_safe(
            f"**{name}**에 대해 내부 DB에서 확인된 관리 정보는 다음과 같습니다.\n"
            f"{bullets}\n\n"
            "키우시는 실내 환경(채광·온도)을 알려주시면 추가로 안내해 드리겠습니다.\n\n"
            f"💡 **요약**: {name}의 기본 생육 및 관리 기준을 내부 DB 자료 기준으로 정리했습니다."
        )

    if web_items:
        bullets = []
        for it in web_items[:3]:
            title = it.get("title") or "공식 기관 자료"
            snippet = re.sub(r"\s+", " ", str(it.get("content") or "")).strip()[:180]
            url = it.get("url") or ""
            line = f"- **{title}**: {snippet}" if snippet else f"- **{title}**"
            if url:
                line += f" ({url})"
            bullets.append(line)
        joined = "\n".join(bullets)
        return _format_markdown_safe(
            f"공식 기관 웹 검색 자료에서 확인된 관련 내용은 다음과 같습니다.\n"
            f"{joined}\n\n"
            "💡 **요약**: 공식 기관 웹 검색 자료에서 확인된 핵심 내용을 정리해 드렸습니다."
        )

    return _format_markdown_safe(
        "제공된 자료에서 질문과 일치하는 정확한 정보를 확인할 수 없습니다.\n"
        "식물명이나 증상을 조금 더 구체적으로 알려주시면 다시 확인해 드리겠습니다.\n\n"
        "💡 **요약**: 제공된 자료에서 질문과 일치하는 근거를 찾지 못했습니다."
    )

def _extract_tavily_items(raw_res: Any) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    if isinstance(raw_res, dict):
        results = raw_res.get("results", [])
    elif isinstance(raw_res, list):
        results = raw_res
    else:
        return []

    for r in results:
        if not isinstance(r, dict):
            continue
        url = str(r.get("url", "")).strip()
        org_name = get_trusted_source_name(url)
        if not org_name:
            continue
        raw_title = str(r.get("title", "")).strip()
        title = (
            f"[{org_name}] {raw_title}"
            if (raw_title and org_name not in raw_title)
            else (raw_title or org_name)
        )
        items.append({
            "title": title,
            "url": url,
            "content": str(r.get("content", "")).strip(),
        })
    return items


async def input_validation_node(state: MainRAGState, min_len: int = 2, max_len: int = 500) -> Dict[str, Any]:
    cleaned = str(state.get("user_query", "")).strip()
    if not cleaned:
        return {
            "user_query": cleaned,
            "input_valid": False,
            "validation_message": "질문이 비어 있어요. 궁금한 식물 이름이나 증상, 돌봄 조건을 입력해 주세요.",
        }
    if len(cleaned) < min_len:
        return {
            "user_query": cleaned,
            "input_valid": False,
            "validation_message": "질문이 너무 짧아요. 구체적인 식물명이나 관리·증상 내용을 조금 더 입력해 주세요.",
        }
    if len(cleaned) > max_len:
        return {
            "user_query": cleaned,
            "input_valid": False,
            "validation_message": f"질문이 너무 길어요({max_len}자 이내). 핵심 질문만 간단히 입력해 주세요.",
        }
    return {"user_query": cleaned, "input_valid": True, "validation_message": "", "error_message": None}


def route_after_input_validation(state: MainRAGState) -> Literal["router_node", "input_error_response"]:
    return "router_node" if state.get("input_valid") else "input_error_response"


async def input_error_response_node(state: MainRAGState) -> Dict[str, Any]:
    return {"answer": state.get("validation_message") or "입력값을 확인해 주세요.", "plant_images": []}


async def router_node(
    state: MainRAGState,
    llm: ChatOpenAI,
    plants_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    query = state["user_query"]
    history_txt = format_history_for_prompt(state.get("chat_history"))

    has_history = bool(state.get("chat_history"))
    is_anaphora_without_history = (not has_history) and any(
        p in query for p in ["그 식물", "이 식물", "저 식물", "그거", "그 아이"]
    )
    if is_anaphora_without_history:
        return {"intent": "missing_context"}

    # 내부 식물 DB에 존재하는 식물명이 질문에 있으면 LLM 오분류 없이 내부 경로로 직행
    if plants_df is not None and not plants_df.empty:
        matched_plant = match_plant_record(query, plants_df)
        if matched_plant:
            if any(k in query for k in ["반점", "시들", "거미줄", "벌레", "진딧물", "응애", "곰팡이", "노랗", "갈변", "병해", "해충"]):
                return {"intent": "diagnosis"}
            if any(k in query for k in ["추천", "비슷한 식물", "다른 식물"]):
                return {"intent": "recommend"}
            return {"intent": "care"}

    prompt = f"""당신은 '우리집 식물집사'의 질문 의도 분류기입니다.
이전 대화 맥락과 현재 질문을 함께 고려해 최대한 내부 식물·병해충 DB(recommend, care, diagnosis)로 처리할 수 있도록 분류하세요.
특정 식물 이름을 지목해 반려동물과 함께 길러도 되는지 묻는 질문은 care로 분류하고, 여러 식물 후보를 추천해 달라는 질문은 recommend로 분류하세요.
식물·원예·반려동물 식물 안전과 전혀 무관한 질문만 out_of_scope로 분류하세요.
아래 4가지 중 단어 하나만 정확히 출력하세요.

- recommend: 식물 추천, 강아지·고양이·반려동물에게 안전한/무독성 식물 찾기, 저광량·초보자·덩굴 등 조건별 식물 추천
- care: 특정 식물의 물주기, 빛/광도, 온도, 분갈이, 배치 장소, 독성 여부 등 생육 환경·관리법 문의
- diagnosis: 잎 반점·황변·갈변·무름·거미줄·진딧물·깍지벌레·응애·곰팡이 등 병해충·증상 진단 문의
- out_of_scope: 식물·원예·반려동물 식물 안전과 전혀 무관한 일반 상식, 요리, 코딩, 날씨, 잡담 등

[이전 대화]
{history_txt}

[현재 질문]
{query}"""

    valid = {"recommend", "care", "diagnosis", "out_of_scope"}
    intent = "out_of_scope"

    try:
        label = (await _invoke_llm_async(llm, prompt)).lower().strip()
        intent = label if label in valid else "out_of_scope"
    except Exception as exc:
        logger.warning("라우터 LLM 호출 실패, 키워드 기반 폴백 사용: %s", exc)

    if intent == "out_of_scope":
        if any(k in query for k in ["추천", "강아지", "고양이", "반려동물", "무독성", "독성"]):
            intent = "recommend"
        elif any(k in query for k in ["물주기", "키우", "키워", "햇빛", "광도", "분갈이", "온도", "그 식물"]):
            intent = "care"
        elif any(k in query for k in ["반점", "시들", "거미줄", "벌레", "진딧물", "응애", "곰팡이", "잎이"]):
            intent = "diagnosis"

    return {"intent": intent}


async def missing_context_response_node(state: MainRAGState) -> Dict[str, Any]:
    return {
        "diagnosis_mode": "missing_context",
        "retrieved_docs": [],
        "plant_images": [],
        "answer": (
            "이전 대화 이력이 초기화되어 어떤 식물을 말씀하시는지 알 수 없어요. "
            "궁금하신 식물 이름을 함께 알려주시면(예: 스파티필럼 독성 여부) 정확히 안내해 드릴게요!"
        ),
    }


def route_by_intent(
    state: MainRAGState,
) -> Literal["missing_context_response", "recommend_retrieve", "care_retrieve", "diagnosis_retrieve", "tavily_fallback"]:
    return {
        "missing_context": "missing_context_response",
        "recommend": "recommend_retrieve",
        "care": "care_retrieve",
        "diagnosis": "diagnosis_retrieve",
        "out_of_scope": "tavily_fallback",
    }.get(state.get("intent", "out_of_scope"), "tavily_fallback")


async def recommend_retrieve_node(
    state: MainRAGState,
    plants_collection,
    embedder: OpenAIEmbeddings,
    plants_df: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    query = state["user_query"]
    persist_dir = _resolve_persist_dir(plants_collection)
    where_clauses: List[Dict[str, Any]] = []
    query_expansions: List[str] = [query, "실내식물 생육환경 광 요구도 물주기"]

    explicitly_no_pets = any(k in query for k in [
        "반려동물 없음", "반려동물은 없", "반려동물 없이", "강아지 없음", "고양이 없음",
        "반려동물을 키우지 않", "반려동물은 키우지 않", "반려동물 안 키우",
    ])
    specific_plant = match_plant_record(query, plants_df) if plants_df is not None else None
    explicit_recommendation = any(k in query for k in ["추천", "어떤 식물", "식물 뭐", "키우기 좋은"])
    is_pet_query = not explicitly_no_pets and not specific_plant and any(
        k in query for k in ["무독성", "안전", "독성 없는", "강아지", "고양이", "반려동물"]
    )
    if is_pet_query and (
        explicit_recommendation or any(k in query for k in ["안전", "무독성", "독성 없는", "독성없는"])
    ):
        where_clauses.append({"toxic_status": "safe"})
        query_expansions.append("반려동물 안전성: 안전함 (Safe) 반려동물에게 안전한(무독성) 식물 ASPCA 기준")
    elif specific_plant and not explicit_recommendation:
        where_clauses.append({"plant_name_ko": specific_plant.get("plant_name_ko", "")})

    if any(k in query for k in ["저광량", "낮은 광량", "어두운", "그늘", "빛이 적"]):
        where_clauses.append({"light_level": "low"})
        query_expansions.append("낮은 광도 저광량 실내 배치")
    elif any(k in query for k in ["직사광", "직사광선"]):
        where_clauses.append({"light_level": "direct"})
        query_expansions.append("광 요구도: 직사광")
    elif any(k in query for k in ["반양지", "밝은 간접광", "간접광"]):
        where_clauses.append({"light_level": "indirect"})
        query_expansions.append("광 요구도: 간접광, 반양지")
    if any(k in query for k in ["초보자", "쉬운", "입문", "잘 죽지"]):
        where_clauses.append({"is_easy_care": True})
        query_expansions.append("관리 난이도: 초보자 관리 요구도: 낮음")
    if any(k in query for k in ["덩굴", "행잉", "늘어지"]):
        where_clauses.append({"is_trailing": True})
        query_expansions.append("생육 형태: 덩굴형")

    where_filter = (
        where_clauses[0] if len(where_clauses) == 1
        else ({"$and": where_clauses} if len(where_clauses) > 1 else None)
    )
    enriched_query = " | ".join(query_expansions)

    try:
        q_emb = await _embed_query_async(embedder, enriched_query)
    except Exception as exc:
        logger.exception("추천 쿼리 임베딩 실패: %s", exc)
        return {
            "retrieved_docs": [],
            "diagnosis_mode": "recommend",
            "metadata_matched": False,
            "error_message": f"임베딩 생성 중 오류가 발생했습니다: {exc}",
        }

    used_metadata_filter = where_filter is not None
    res = {"documents": [[]], "metadatas": [[]], "distances": [[]]}

    try:
        res = await _query_collection_with_refresh(
            plants_collection,
            "plants",
            persist_dir,
            query_embeddings=[q_emb],
            n_results=5,
            where=where_filter,
        )
        if not res.get("documents") or not res["documents"][0]:
            if used_metadata_filter:
                used_metadata_filter = False
                res = await _query_collection_with_refresh(
                    plants_collection,
                    "plants",
                    persist_dir,
                    query_embeddings=[q_emb],
                    n_results=5,
                )
            else:
                return {"retrieved_docs": [], "diagnosis_mode": "recommend", "metadata_matched": False}
    except Exception as exc:
        logger.warning("필터 포함 추천 검색 실패, 무필터 검색 재시도: %s", exc)
        used_metadata_filter = False
        try:
            res = await _query_collection_with_refresh(
                plants_collection,
                "plants",
                persist_dir,
                query_embeddings=[q_emb],
                n_results=5,
            )
        except Exception as exc2:
            logger.exception("무필터 추천 검색도 실패: %s", exc2)
            return {
                "retrieved_docs": [],
                "diagnosis_mode": "recommend",
                "metadata_matched": False,
                "error_message": f"식물 DB 검색 중 오류가 발생했습니다: {exc2}",
            }

    docs = []
    for doc, meta, dist in zip(
        res.get("documents", [[]])[0],
        res.get("metadatas", [[]])[0],
        res.get("distances", [[]])[0],
    ):
        sim = max(0.0, 1.0 - float(dist))
        docs.append({
            "type": "plant_recommend",
            "name": meta.get("plant_name_ko", ""),
            "toxic_status": meta.get("toxic_status", "unknown"),
            "image_url": meta.get("image_url", ""),
            "source_name": meta.get("source_name", "농촌진흥청 농사로 · Grovia/ASPCA"),
            "source_urls": meta.get("source_urls", ""),
            "document": doc,
            "raw_similarity": round(sim, 4),
            "effective_similarity": round(sim, 4),
            "is_care_pest_match": False,
        })

    return {
        "retrieved_docs": docs,
        "diagnosis_mode": "recommend",
        "metadata_matched": used_metadata_filter and len(docs) > 0,
    }


def _expand_related_varieties(
    seed_records: List[Dict[str, Any]],
    plants_df: pd.DataFrame,
    max_total: int = 6,
) -> List[Dict[str, Any]]:
    """선택된 대표 식물과 같은 속/품종 계열 레코드까지 함께 수집합니다."""
    if not seed_records or plants_df is None or plants_df.empty:
        return seed_records

    expanded: List[Dict[str, Any]] = []
    seen_ids = set()

    def _add(rec: Dict[str, Any]) -> None:
        if len(expanded) >= max_total:
            return
        mid = str(rec.get("master_id") or rec.get("plant_name_ko") or "").strip()
        if mid and mid not in seen_ids:
            seen_ids.add(mid)
            expanded.append(rec)

    for r in seed_records:
        _add(r)

    anchor_tokens: List[str] = []
    for r in seed_records[:2]:
        p_name = str(r.get("plant_name_ko") or "").strip()
        if p_name:
            head_tok = p_name.split()[0].strip()
            if len(head_tok) >= 2 and head_tok not in anchor_tokens:
                anchor_tokens.append(head_tok)

    if anchor_tokens and len(expanded) < max_total:
        for _, row in plants_df.iterrows():
            p_name = str(row.get("plant_name_ko") or "").strip()
            aliases = str(row.get("search_aliases_normalized") or "").strip()
            haystack = f"{p_name} {aliases}".lower()
            if any(tok.lower() in haystack for tok in anchor_tokens):
                _add(row.to_dict())
            if len(expanded) >= max_total:
                break

    return expanded


async def care_retrieve_node(
    state: MainRAGState,
    plants_df: pd.DataFrame,
    plants_collection,
    embedder: OpenAIEmbeddings,
) -> Dict[str, Any]:
    query = state["user_query"]
    persist_dir = _resolve_persist_dir(plants_collection)
    seed_matches = match_plant_records(query, plants_df, max_matches=8)

    if not seed_matches and state.get("chat_history"):
        for turn in reversed(state["chat_history"]):
            seed_matches = match_plant_records(turn.get("content", ""), plants_df, max_matches=8)
            if seed_matches:
                break

    matched_plants = _expand_related_varieties(seed_matches, plants_df, max_total=6)

    plant_info = matched_plants[0] if matched_plants else None
    matched_names = list(
        dict.fromkeys(
            str(p.get("plant_name_ko", "")).strip()
            for p in matched_plants
            if str(p.get("plant_name_ko", "")).strip()
        )
    )
    detected_plant = matched_names[0] if matched_names else None

    if len(matched_names) == 1:
        where_filter = {"plant_name_ko": matched_names[0]}
    elif len(matched_names) > 1:
        where_filter = {"plant_name_ko": {"$in": matched_names}}
    else:
        where_filter = None

    try:
        q_emb = await _embed_query_async(
            embedder, f"{query} | 식물명 생육환경 물주기 광 요구도 반려동물 안전성"
        )
        res = await _query_collection_with_refresh(
            plants_collection,
            "plants",
            persist_dir,
            query_embeddings=[q_emb],
            n_results=max(6, len(matched_names) * 2) if matched_names else 4,
            where=where_filter,
        )
    except Exception as exc:
      logger.warning("ChromaDB 관리 검색 실패, CSV 마스터 데이터로 폴백합니다: %s", exc)
      fallback_docs = []
      for rec in matched_plants:
          p_name = str(rec.get("plant_name_ko", "")).strip()
          chunk = str(rec.get("rag_context_chunk", "")).strip()
          if p_name and chunk:
              fallback_docs.append({
                  "type": "plant_care",
                  "name": p_name,
                  "toxic_status": rec.get("toxic_status", "unknown"),
                  "image_url": rec.get("image_url", ""),
                  "source_name": rec.get("source_name", "농촌진흥청 농사로 · Grovia/ASPCA"),
                  "source_urls": rec.get("source_urls", ""),
                  "document": chunk,
                  "raw_similarity": 0.5,
                  "effective_similarity": 0.65,
                  "is_care_pest_match": False,
              })
      return {
          "detected_plant": detected_plant,
          "plant_info": plant_info,
          "retrieved_docs": fallback_docs,
          "diagnosis_mode": "care_multi_variety" if len(matched_names) > 1 else "care",
          "metadata_matched": len(fallback_docs) > 0,
      }
    docs = []
    seen_doc_names = set()
    for doc, meta, dist in zip(
        res.get("documents", [[]])[0],
        res.get("metadatas", [[]])[0],
        res.get("distances", [[]])[0],
    ):
        sim = max(0.0, 1.0 - float(dist))
        p_name = meta.get("plant_name_ko", "")
        seen_doc_names.add(p_name)
        docs.append({
            "type": "plant_care",
            "name": p_name,
            "toxic_status": meta.get("toxic_status", "unknown"),
            "image_url": meta.get("image_url", ""),
            "source_name": meta.get("source_name", "농촌진흥청 농사로 · Grovia/ASPCA"),
            "source_urls": meta.get("source_urls", ""),
            "document": doc,
            "raw_similarity": round(sim, 4),
            "effective_similarity": round(sim + (0.15 if matched_names else 0.0), 4),
            "is_care_pest_match": False,
        })

    top_sim = docs[0]["raw_similarity"] if docs else 0.2
    for rec in matched_plants:
        p_name = str(rec.get("plant_name_ko", "")).strip()
        chunk = str(rec.get("rag_context_chunk", "")).strip()
        if p_name and chunk and p_name not in seen_doc_names:
            seen_doc_names.add(p_name)
            docs.append({
                "type": "plant_care",
                "name": p_name,
                "toxic_status": rec.get("toxic_status", "unknown"),
                "image_url": rec.get("image_url", ""),
                "source_name": rec.get("source_name", "농촌진흥청 농사로 · Grovia/ASPCA"),
                "source_urls": rec.get("source_urls", ""),
                "document": chunk,
                "raw_similarity": top_sim,
                "effective_similarity": round(top_sim + 0.15, 4),
                "is_care_pest_match": False,
            })

    # 식물명이 내부 DB에 매칭되지 않았을 때, 질문의 대상 명사가 문서에 없으면 가짜 통과 차단
    if not matched_names and docs:
        stopwords = {
            "어떻게", "키워", "키우", "물주기", "분갈이", "햇빛", "광도",
            "관리", "방법", "알려줘", "식물", "독성", "고양이", "강아지", "반려동물",
        }
        subject_tokens = [
            re.sub(r"(은|는|이|가|을|를|의|에|에서|로|으로|랑|이랑|과|와)$", "", tok)
            for tok in re.findall(r"[가-힣A-Za-z0-9]{2,}", query)
        ]
        subject_tokens = [t for t in subject_tokens if len(t) >= 2 and t not in stopwords]
        if subject_tokens:
            docs = [
                d for d in docs
                if any(t.lower() in f"{d.get('name', '')} {d.get('document', '')}".lower() for t in subject_tokens)
            ]

    mode = "care_multi_variety" if len(matched_names) > 1 else "care"
    return {
        "detected_plant": detected_plant,
        "plant_info": plant_info,
        "retrieved_docs": docs,
        "diagnosis_mode": mode,
        "metadata_matched": len(matched_names) > 0 and len(docs) > 0,
    }


async def diagnosis_retrieve_node(
    state: MainRAGState,
    plants_df: pd.DataFrame,
    pests_collection,
    diseases_collection,
    embedder: OpenAIEmbeddings,
) -> Dict[str, Any]:
    query = state["user_query"]
    persist_dir = _resolve_persist_dir(pests_collection)
    plant_info = match_plant_record(query, plants_df)
    if not plant_info and state.get("chat_history"):
        for turn in reversed(state["chat_history"]):
            plant_info = match_plant_record(turn.get("content", ""), plants_df)
            if plant_info:
                break

    detected_plant = plant_info["plant_name_ko"] if plant_info else None
    care_pests_raw = str(plant_info.get("care_pests", "")).strip() if plant_info else ""
    care_pest_list = [p.strip() for p in care_pests_raw.split(",") if p.strip()]

    if care_pest_list:
        search_query = f"{query} | 주의 해충: {', '.join(care_pest_list)}"
    elif detected_plant:
        search_query = f"{detected_plant} {query}"
    else:
        search_query = query

    try:
        q_emb = await _embed_query_async(embedder, search_query)
        pest_res, dis_res = await asyncio.gather(
            _query_collection_with_refresh(
                pests_collection,
                "pests",
                persist_dir,
                query_embeddings=[q_emb],
                n_results=4,
            ),
            _query_collection_with_refresh(
                diseases_collection,
                "diseases",
                persist_dir,
                query_embeddings=[q_emb],
                n_results=4,
            ),
        )
    except Exception as exc:
        logger.exception("병해충 검색 실패: %s", exc)
        return {
            "detected_plant": detected_plant,
            "plant_info": plant_info,
            "retrieved_docs": [],
            "diagnosis_mode": "no_match",
            "metadata_matched": False,
            "error_message": f"병해충 DB 검색 중 오류가 발생했습니다: {exc}",
        }

    pest_candidates: List[Dict[str, Any]] = []
    disease_candidates: List[Dict[str, Any]] = []

    for doc, meta, dist in zip(
        pest_res.get("documents", [[]])[0],
        pest_res.get("metadatas", [[]])[0],
        pest_res.get("distances", [[]])[0],
    ):
        sim = max(0.0, 1.0 - float(dist))
        pest_name = meta.get("pest_name_ko", "") or ""
        is_care_pest_match = any(
            cp.lower() in pest_name.lower() or cp.lower() in doc.lower()
            for cp in care_pest_list
        )
        pest_candidates.append({
            "type": "pest",
            "name": pest_name,
            "crop_name": meta.get("crop_name", ""),
            "source_name": meta.get("source_name", "농촌진흥청 NCPMS"),
            "source_record_id": meta.get("source_record_id", ""),
            "document": doc,
            "raw_similarity": round(sim, 4),
            "effective_similarity": round(sim + (0.08 if is_care_pest_match else 0.0), 4),
            "is_care_pest_match": is_care_pest_match,
        })

    for doc, meta, dist in zip(
        dis_res.get("documents", [[]])[0],
        dis_res.get("metadatas", [[]])[0],
        dis_res.get("distances", [[]])[0],
    ):
        sim = max(0.0, 1.0 - float(dist))
        dis_name = meta.get("disease_name_ko", "") or ""
        disease_candidates.append({
            "type": "disease",
            "name": dis_name,
            "crop_name": meta.get("crop_name", ""),
            "source_name": meta.get("source_name", "농촌진흥청 NCPMS"),
            "source_record_id": meta.get("source_record_id", ""),
            "document": doc,
            "raw_similarity": round(sim, 4),
            "effective_similarity": round(sim, 4),
            "is_care_pest_match": False,
        })

    matched_pests = [p for p in pest_candidates if p["is_care_pest_match"]]

    if detected_plant:
        if matched_pests:
            mode = "pest_matched"
            combined = matched_pests + disease_candidates
        elif disease_candidates:
            mode = "disease_only"
            combined = disease_candidates
        elif pest_candidates:
            mode = "pest_unmatched_fallback"
            combined = pest_candidates
        else:
            mode = "no_match"
            combined = []
    else:
        combined = pest_candidates + disease_candidates
        mode = "no_plant_symptom_only" if combined else "no_match"

    combined.sort(key=lambda x: x["effective_similarity"], reverse=True)
    return {
        "detected_plant": detected_plant,
        "plant_info": plant_info,
        "retrieved_docs": combined[:4],
        "diagnosis_mode": mode,
        "metadata_matched": len(matched_pests) > 0,
    }


async def second_similarity_verify_node(
    state: MainRAGState,
    similarity_threshold: float = 0.25,
    metadata_matched_threshold: float = 0.12,
) -> Dict[str, Any]:
    docs = state.get("retrieved_docs", [])
    threshold = metadata_matched_threshold if state.get("metadata_matched") else similarity_threshold
    passed = [
        d for d in docs
        if float(d.get("effective_similarity", d.get("raw_similarity", 0.0))) >= threshold
    ]
    return {
        "retrieved_docs": passed,
        "similarity_passed": len(passed) > 0,
    }


def route_after_similarity(
    state: MainRAGState,
) -> Literal["generate_response", "tavily_fallback"]:
    return "generate_response" if state.get("similarity_passed") else "tavily_fallback"


def _build_pet_rule(intent: str, asked_pet_toxicity: bool) -> str:
    """반려동물 안전성 안내 규칙. DB 응답/웹 폴백 프롬프트가 같은 규칙을 쓰도록 한 곳에서 관리합니다."""
    if asked_pet_toxicity:
        return "질문한 반려동물 안전성·독성 여부와 주의사항을 명확히 안내하세요."
    if intent == "recommend":
        return "추천하는 식물의 반려동물 안전성 상태를 핵심 관리법 항목으로 한 줄 간결히 포함하세요. (자료에서 확인된 경우에 한함)"
    return (
        "사용자가 반려동물 독성·안전성을 묻지 않았으므로 관련 내용을 불필요하게 덧붙이지 마세요. "
        "(단, 약제나 분무액을 직접 사용하는 방제 안내라면 약제 주의만 간략히 안내하세요.)"
    )


async def tavily_fallback_node(
    state: MainRAGState,
    tavily_tool: TavilySearch,
    llm: ChatOpenAI,
    max_results: int = 5,
) -> Dict[str, Any]:
    query = state["user_query"]
    history_txt = format_history_for_prompt(state.get("chat_history"))
    is_out_of_scope = state.get("intent") == "out_of_scope"
    reason = "범위 외 질문" if is_out_of_scope else "내부 DB 근거 부족"

    try:
        # tavily_fallback_node 내부 search_query 부분 (보도자료 대신 재배·관리 문서 검색)
        if is_out_of_scope:
            search_query = query
        elif any(k in query for k in ["병해", "해충", "반점", "시들", "벌레", "진딧물", "응애", "곰팡이"]):
            search_query = f"{query} 방제 증상"
        else:
            search_query = f"{query} 식물 재배 관리 물주기 햇빛"
        raw_res = await _invoke_tavily_async(
            tavily_tool,
            {
                "query": search_query,
                "include_domains": TRUSTED_DOMAINS,
            },
        )
        web_items = _extract_tavily_items(raw_res)[:max_results]
    # tavily_fallback_node 내부 LLM 호출 except 블록
    except Exception as exc:
        logger.exception("외부 검색 요약 LLM 호출 실패, 원문 기반 폴백 답변 생성: %s", exc)
        return {
            "diagnosis_mode": "web_fallback",
            "web_search_results": web_items,
            "error_message": str(exc),
            "answer": _build_resilient_answer(query, web_items=web_items),
        }

    if not web_items:
        return {
            "diagnosis_mode": "web_fallback",
            "web_search_results": [],
            "answer": _format_markdown_safe(
                "제공된 자료(내부 DB 및 농촌진흥청·국립수목원 등 공식 8개 기관 웹 자료)에서 질문과 일치하는 정확한 정보를 확인할 수 없습니다.\n"
                "식물명이나 증상이 나타난 부위, 돌봄 조건을 조금 더 구체적으로 알려주시면 다시 확인해 드리겠습니다.\n\n"
                "💡 **요약**: 제공된 자료에서 질문과 일치하는 근거를 찾지 못했습니다."
            ),
        }

    formatted_sources = "\n\n".join(
        f"[검색 {i}] 제목: {it['title'] or '제목 없음'}\n"
        f"URL: {it['url'] or 'URL 없음'}\n"
        f"내용: {it['content']}"
        for i, it in enumerate(web_items, 1)
    )

    out_of_scope_guide = (
        "질문이 반려식물·원예·병해충·반려동물 식물 안전과 직접 관련이 적은 경우, "
        "외부 검색 자료에 근거가 있으면 간략히 안내하되 반려식물·병해충·독성 상담 전용 안내를 덧붙이세요."
        if is_out_of_scope
        else "내부 DB가 아닌 공식 기관 외부 웹 검색 결과 기반 안내임을 자연스럽게 밝혀주세요."
    )

    pet_rule = _build_pet_rule(str(state.get("intent") or ""), _user_asked_pet_toxicity(query))

    prompt = f"""{CORE_HOUSEKEEPER_PRINCIPLES}


[이전 대화]
{history_txt}

[사용자 질문]
{query}

[내부 DB 자료]
없음 (이번 질문은 외부 검색 자료만 사용합니다.)

[외부 검색 자료]
{formatted_sources}

[외부 웹 검색 전용 규칙] (위 핵심 원칙을 외부 검색 답변에 맞게 구체화한 것이며, 충돌하면 핵심 원칙을 우선하세요.)
1. {out_of_scope_guide}
2. [외부 검색 자료]에 없는 수치·약제·효능·진단은 절대 생성하지 마세요.
3. {pet_rule}
"""

    try:
        ans = await _invoke_llm_async(llm, prompt)
        ans = _format_markdown_safe(ans)
    except Exception as exc:
        logger.exception("외부 검색 요약 LLM 호출 실패: %s", exc)
        fallback_bullets = "\n".join(
            f"- {it['title'] or '참고 자료'}: {it['url'] or it['content'][:120]}"
            for it in web_items[:3]
        )
        return {
            "diagnosis_mode": "web_fallback",
            "web_search_results": web_items,
            "error_message": str(exc),
            "answer": _format_markdown_safe(
                "외부 웹 검색 결과는 확보했으나 답변 생성 중 오류가 발생했습니다. "
                f"참고 링크를 확인해 주세요:\n{fallback_bullets}"
            ),
        }

    return {
        "diagnosis_mode": "web_fallback",
        "web_search_results": web_items,
        "answer": ans,
    }


async def generate_response_node(
    state: MainRAGState,
    llm: ChatOpenAI,
) -> Dict[str, Any]:
    intent = state.get("intent", "")
    mode = state.get("diagnosis_mode", "")
    history_txt = format_history_for_prompt(state.get("chat_history"))

    plant_ctx = ""
    if state.get("plant_info"):
        pi = state["plant_info"]
        aliases_txt = pi.get("search_aliases_normalized") or pi.get("search_aliases") or ""
        plant_ctx = (
            f"식물명: {pi.get('plant_name_ko')} | 별칭(이명): {aliases_txt or '없음'} | "
            f"독성상태: {pi.get('pet_safety_label')} | 주의해충: {pi.get('care_pests') or '미등록'}"
        )

    retrieved_docs = state.get("retrieved_docs", [])
    evidence_text = "\n\n".join(
        f"[근거 {i}] 출처={d.get('source_name')} | 항목={d.get('name')} | "
        f"주의해충일치={d.get('is_care_pest_match')}\n{d.get('document')}"
        for i, d in enumerate(retrieved_docs, 1)
    )

    multi_targets = list(
        dict.fromkeys(
            str(d.get("name", "")).strip()
            for d in retrieved_docs
            if str(d.get("name", "")).strip()
        )
    )

    asked_pet_toxicity = _user_asked_pet_toxicity(state.get("user_query", ""))
    web_rule = "[내부 DB 자료]에 있는 사실만 기준으로 답하세요. 외부 웹 검색 자료는 사용하지 않습니다."

    q_lower = str(state.get("user_query", "")).lower()
    has_prior_turn = bool(state.get("chat_history"))
    explicit_multi_request = any(
        tok in q_lower
        for tok in [
            "여러 개", "여러개", "2-3", "세 가지", "3가지",
            "몇 가지", "비교", "목록", "다른 식물", "더 추천",
        ]
    ) or (
        has_prior_turn
        and any(tok in q_lower for tok in ["다른 거", "다른것", "또 추천", "추가로", "더 알려"])
    )

    is_multi_variety = (mode == "care_multi_variety" and len(multi_targets) > 1) or (
        intent == "care" and len(multi_targets) > 1
    )

    extra_rule = ""
    if mode == "disease_only":
        extra_rule = (
            "식물명의 주의 해충 매뉴얼과는 직접 일치하지 않으며, 유사 증상 병해(diseases) "
            "매뉴얼 기준으로 참고 안내한다는 점을 명확히 밝히세요. 본문 첫 문단에서 대표 병해명을 `**병해충명**`으로 굵게 표기하세요."
        )
    elif mode == "pest_unmatched_fallback":
        extra_rule = (
            "식물명의 주의 해충과 정확히 일치하지는 않으나 유사 증상 기준으로 참고할 수 있는 "
            "해충 후보임을 구분해 안내하세요. 본문 첫 문단에서 대표 병해명을 `**병해충명**`으로 굵게 표기하세요."
        )
    elif mode == "no_plant_symptom_only":
        extra_rule = (
            "특정 식물명이 없는 질문이므로 증상 유사도 기준 병해충 후보를 안내하고, "
            "식물명을 알려주면 주의 해충과 실내 관리 환경에 맞춰 더 구체적으로 볼 수 있음을 안내하세요. "
            "본문 첫 문단에서 대표 병해명을 `**병해충명**`으로 굵게 표기하세요."
        )
    elif is_multi_variety:
        targets_str = ", ".join(multi_targets)
        sections_guide = "\n".join(f"### {t}" for t in multi_targets)
        extra_rule = (
            f"관련 종({targets_str})별로 `### 종명` 소제목을 나누어 답하세요.\n"
            f"반드시 포함할 소제목:\n{sections_guide}\n"
            "각 종의 자료에 확인된 항목만 간결히 적고, 자료에 없는 항목은 길게 설명하지 말고 '자료 미기재'로만 짧게 표시하세요."
        )
    elif intent == "recommend":
        common_recommend_rule = (
            "toxic_status가 정확히 'toxic'일 때만 독성 위험 경고를 하세요. 'safe'는 자료상 안전 분류, "
            "'unknown'은 미확인으로 표현하고 안전 또는 독성으로 단정하지 마세요. "
            "자료에 직사광 내성이 없으면 내성을 추정하지 말고 해당 정보가 확인되지 않았다고 구분하세요."
        )
        if explicit_multi_request:
            extra_rule = (
                "사용자가 복수 추천 또는 비교를 요청했으므로 조건에 맞는 식물을 최대 3종까지 1. 2. 3. 번호 목록으로 제안하고 "
                "광 요구도, 물주기, 난이도와 확인된 반려동물 안전성을 간결하게 적으세요. "
                + common_recommend_rule
            )
        else:
            extra_rule = (
                "사용자가 복수 추천을 명시하지 않았으므로 검색된 자료 중 조건에 가장 잘 부합하는 **단 1가지 식물만** 선정해 "
                "추천 이유와 핵심 관리법을 안내하세요. "
                + common_recommend_rule
            )

    pet_rule = _build_pet_rule(intent, asked_pet_toxicity)

    multi_targets_line = (
        ", ".join(multi_targets)
        if len(multi_targets) > 1 and intent != "recommend"
        else "단일 또는 해당 없음"
    )

    prompt = f"""{CORE_HOUSEKEEPER_PRINCIPLES}


[이전 대화]
{history_txt}

[현재 의도] {intent} (모드: {mode})
[식물 맥락] {plant_ctx or '없음'}
[다중 대상 종] {multi_targets_line}
[사용자 질문] {state["user_query"]}

[내부 DB 자료]
{evidence_text or '없음'}

[외부 검색 자료]
없음

[이번 질문 세부 규칙] (위 핵심 원칙을 이 질문에 맞게 구체화한 것이며, 충돌하면 핵심 원칙을 우선하세요.)
1. {web_rule}
2. {extra_rule or '근거 기반으로 정확하고 친절하게 설명하세요.'}
3. {pet_rule}
"""

    try:
        ans = await _invoke_llm_async(llm, prompt)
        ans = _format_markdown_safe(ans)
        return {"answer": ans}
    except Exception as exc:
      logger.exception("응답 생성 LLM 호출 실패, 내부 DB 원문 기반 폴백 답변 생성: %s", exc)
      return {
          "error_message": str(exc),
          "answer": _build_resilient_answer(state.get("user_query", ""), internal_docs=retrieved_docs),
      }


async def attach_plant_images_node(
    state: MainRAGState,
    plants_df: pd.DataFrame,
    tavily_tool: TavilySearch,
) -> Dict[str, Any]:
    history_plants = _extract_history_plant_names(state.get("chat_history"), plants_df)
    current_plant = str(state.get("detected_plant") or "").strip()
    if not current_plant and state.get("plant_info"):
        current_plant = str(state["plant_info"].get("plant_name_ko") or "").strip()

    candidate_current = [current_plant] if current_plant else []
    for d in (state.get("retrieved_docs") or []):
        d_name = str(d.get("name") or "").strip()
        if d_name and d_name not in candidate_current:
            candidate_current.append(d_name)

    if any(cp in history_plants for cp in candidate_current):
        logger.info("[attach_plant_images] 동일 식물(%s) 연속 질문이므로 이미지를 생략합니다.", candidate_current)
        return {"plant_images": []}

    imgs = await resolve_plant_images(
        answer_text=state.get("answer", ""),
        user_query=state.get("user_query", ""),
        retrieved_docs=state.get("retrieved_docs", []),
        plants_df=plants_df,
        tavily_tool=tavily_tool,
        detected_plant=state.get("detected_plant"),
        plant_info=state.get("plant_info"),
        max_plants=1,
        allow_query_name_fallback=state.get("intent") in {"care", "recommend", "out_of_scope"},
    )
    return {"plant_images": (imgs or [])[:1]}


def build_housekeeper_graph(
    plants_df: pd.DataFrame,
    plants_collection,
    pests_collection,
    diseases_collection,
    embedder: OpenAIEmbeddings,
    llm: ChatOpenAI,
    tavily_tool: TavilySearch,
    similarity_threshold: float = 0.25,
    metadata_matched_threshold: float = 0.12,
):
    graph = StateGraph(MainRAGState)

    async def _input_validation(s: MainRAGState) -> Dict[str, Any]:
        return await input_validation_node(s)

    async def _missing_context_response(s: MainRAGState) -> Dict[str, Any]:
        return await missing_context_response_node(s)

    async def _input_error_response(s: MainRAGState) -> Dict[str, Any]:
        return await input_error_response_node(s)

    async def _router_node(s: MainRAGState) -> Dict[str, Any]:
        return await router_node(s, llm, plants_df)

    async def _recommend_retrieve(s: MainRAGState) -> Dict[str, Any]:
        return await recommend_retrieve_node(s, plants_collection, embedder, plants_df)

    async def _care_retrieve(s: MainRAGState) -> Dict[str, Any]:
        return await care_retrieve_node(s, plants_df, plants_collection, embedder)

    async def _diagnosis_retrieve(s: MainRAGState) -> Dict[str, Any]:
        return await diagnosis_retrieve_node(
            s, plants_df, pests_collection, diseases_collection, embedder
        )

    async def _tavily_fallback(s: MainRAGState) -> Dict[str, Any]:
        return await tavily_fallback_node(s, tavily_tool, llm)

    async def _second_similarity_verify(s: MainRAGState) -> Dict[str, Any]:
        return await second_similarity_verify_node(
            s,
            similarity_threshold=similarity_threshold,
            metadata_matched_threshold=metadata_matched_threshold,
        )

    async def _generate_response(s: MainRAGState) -> Dict[str, Any]:
        return await generate_response_node(s, llm)

    async def _attach_plant_images(s: MainRAGState) -> Dict[str, Any]:
        return await attach_plant_images_node(s, plants_df, tavily_tool)

    graph.add_node("input_validation", _input_validation)
    graph.add_node("input_error_response", _input_error_response)
    graph.add_node("missing_context_response", _missing_context_response)
    graph.add_node("router_node", _router_node)
    graph.add_node("recommend_retrieve", _recommend_retrieve)
    graph.add_node("care_retrieve", _care_retrieve)
    graph.add_node("diagnosis_retrieve", _diagnosis_retrieve)
    graph.add_node("tavily_fallback", _tavily_fallback)
    graph.add_node("second_similarity_verify", _second_similarity_verify)
    graph.add_node("generate_response", _generate_response)
    graph.add_node("attach_plant_images", _attach_plant_images)

    graph.add_edge(START, "input_validation")
    graph.add_conditional_edges(
        "input_validation",
        route_after_input_validation,
        {
            "router_node": "router_node",
            "input_error_response": "input_error_response",
        },
    )
    graph.add_edge("input_error_response", END)
    graph.add_edge("missing_context_response", END)

    graph.add_conditional_edges(
        "router_node",
        route_by_intent,
        {
            "missing_context_response": "missing_context_response",
            "recommend_retrieve": "recommend_retrieve",
            "care_retrieve": "care_retrieve",
            "diagnosis_retrieve": "diagnosis_retrieve",
            "tavily_fallback": "tavily_fallback",
        },
    )

    for src in ["recommend_retrieve", "care_retrieve", "diagnosis_retrieve"]:
        graph.add_edge(src, "second_similarity_verify")

    graph.add_conditional_edges(
        "second_similarity_verify",
        route_after_similarity,
        {
            "generate_response": "generate_response",
            "tavily_fallback": "tavily_fallback",
        },
    )

    graph.add_edge("generate_response", "attach_plant_images")
    graph.add_edge("tavily_fallback", "attach_plant_images")
    graph.add_edge("attach_plant_images", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


async def ask_as_user_async(
    app,
    history_store: UserHistoryStore,
    user_id: str,
    user_query: str,
    reset_seq: int = 0,
) -> Dict[str, Any]:
    past_history = history_store.load_history(user_id)
    config = {"configurable": {"thread_id": make_thread_id(user_id, reset_seq=reset_seq)}}

    try:
        state_out = await app.ainvoke(
            {
                "user_query": user_query,
                "user_id": user_id,
                "chat_history": past_history,
            },
            config=config,
        )
    except Exception as exc:
        logger.exception("그래프 비동기 실행 중 오류(user_id=%s): %s", user_id, exc)
        err_ans = _format_markdown_safe("질문을 처리하는 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.")
        updated_history = history_store.append_turn(
            user_id=user_id,
            user_msg=str(user_query),
            assistant_msg=err_ans,
        )
        return {
            "user_query": user_query,
            "user_id": user_id,
            "chat_history": updated_history,
            "plant_images": [],
            "error_message": str(exc),
            "answer": err_ans,
        }

    answer_text = _format_markdown_safe(str(state_out.get("answer", "") or ""))
    sources: List[Dict[str, Any]] = []
    seen_sources = set()
    for item in state_out.get("retrieved_docs", []) or []:
        label = str(item.get("source_name") or "내부 자료").strip()
        doc_text = str(item.get("document") or "").strip()
        raw_sim = item.get("raw_similarity")
        dist_val = round(1.0 - float(raw_sim), 4) if isinstance(raw_sim, (int, float)) else ""
        urls = [u.strip() for u in str(item.get("source_urls") or "").split("|") if u.strip()]
        if urls:
            for url in urls:
                key = (label, url)
                if key not in seen_sources:
                    sources.append({
                        "label": label,
                        "url": url,
                        "type": "internal",
                        "collection": str(item.get("type") or ""),
                        "distance": dist_val,
                        "snippet": doc_text,
                    })
                    seen_sources.add(key)
        else:
            key = (label, "")
            if key not in seen_sources:
                sources.append({
                    "label": label,
                    "url": "",
                    "type": "internal",
                    "collection": str(item.get("type") or ""),
                    "distance": dist_val,
                    "snippet": doc_text,
                })
                seen_sources.add(key)

    for item in state_out.get("web_search_results", []) or []:
        label = str(item.get("title") or item.get("url") or "외부 검색").strip()
        url = str(item.get("url") or "").strip()
        snippet = str(item.get("content") or "").strip()
        key = (label, url)
        if key not in seen_sources:
            sources.append({
                "label": label,
                "url": url,
                "type": "external",
                "snippet": snippet,
            })
            seen_sources.add(key)

    images = state_out.get("plant_images", []) or []
    updated_history = history_store.append_turn(
        user_id=user_id,
        user_msg=str(user_query),
        assistant_msg=answer_text,
        assistant_sources=sources,
        assistant_images=images,
    )
    state_out["answer"] = answer_text
    state_out["chat_history"] = updated_history
    state_out["citations"] = sources
    return state_out