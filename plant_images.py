import asyncio
import logging
import re
from typing import Any, Dict, List, Optional

import pandas as pd
from langchain_tavily import TavilySearch

from config import is_likely_image_url, is_valid_url

logger = logging.getLogger("plant_housekeeper.images")


async def _invoke_tavily_async(tavily_tool: TavilySearch, payload: Dict[str, Any]) -> Any:
    if hasattr(tavily_tool, "ainvoke"):
        return await tavily_tool.ainvoke(payload)
    return await asyncio.to_thread(tavily_tool.invoke, payload)


def _extract_row_aliases(row: Any) -> List[str]:
    """식물 행의 정식명·별칭·학명에서 검색 가능한 개별 토큰을 추출합니다."""
    raw_fields = [
        str(row.get("plant_name_ko", "")),
        str(row.get("search_aliases_normalized", "")),
        str(row.get("search_aliases", "")),
        str(row.get("plant_name_en", "")),
        str(row.get("scientific_name", "")),
    ]
    tokens: List[str] = []
    seen = set()
    for field in raw_fields:
        for part in re.split(r"[|,;/]+", field):
            part = part.strip()
            if not part or part.casefold() in {"none", "nan", "<na>"}:
                continue
            sub_parts = [part]
            if "(" in part or "[" in part:
                sub_parts.extend(re.split(r"[()\[\]]", part))
            for sp in sub_parts:
                clean_tok = sp.strip()
                key = clean_tok.casefold()
                if len(clean_tok) >= 2 and key not in {"none", "nan", "<na>"} and key not in seen:
                    seen.add(key)
                    tokens.append(clean_tok)
    return tokens


def match_plant_records(
    query: str,
    plants_df: pd.DataFrame,
    max_matches: int = 8,
) -> List[Dict[str, Any]]:
    """질문에서 정식 식물명 및 별칭(쉼표·파이프·괄호 포함)을 찾아 우선순위순으로 반환합니다."""
    try:
        q_lower = str(query or "").casefold().strip()
        q_compact = re.sub(r"\s+", "", q_lower)
        if not q_lower or plants_df is None or plants_df.empty:
            return []

        scored: List[tuple[int, int, Dict[str, Any]]] = []
        for _, row in plants_df.iterrows():
            name = str(row.get("plant_name_ko", "")).strip()
            name_lower = name.casefold()
            name_compact = re.sub(r"\s+", "", name_lower)

            if len(name) >= 2 and (name_lower in q_lower or (name_compact and name_compact in q_compact)):
                scored.append((2, len(name), row.to_dict()))
                continue

            best_alias_len = 0
            for tok in _extract_row_aliases(row):
                t_lower = tok.casefold()
                t_compact = re.sub(r"\s+", "", t_lower)
                if t_lower in q_lower or (len(t_compact) >= 2 and t_compact in q_compact):
                    best_alias_len = max(best_alias_len, len(tok))
            if best_alias_len > 0:
                scored.append((1, best_alias_len, row.to_dict()))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        results: List[Dict[str, Any]] = []
        seen_ids = set()
        for _, _, rec in scored:
            rid = str(rec.get("master_id") or rec.get("plant_name_ko") or "").strip()
            if rid and rid not in seen_ids:
                seen_ids.add(rid)
                results.append(rec)
                if len(results) >= max_matches:
                    break
        return results
    except Exception as exc:
        logger.warning("식물 레코드 다중 매칭 중 오류: %s", exc)
        return []


def match_plant_record(query: str, plants_df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """정확한 식물명·가장 구체적인 별칭 1건을 반환합니다."""
    matches = match_plant_records(query, plants_df, max_matches=1)
    return matches[0] if matches else None


# ── 이미지 대상 식물 선정: 점수제 ─────────────────────────────────────────
# 점수가 높을수록 우선합니다. (질문 속 식물명 > 답변에 언급된 검색 문서 > 감지된 식물 > 답변 본문 속 단어)
SCORE_QUERY_NAME = 100.0        # 사용자 질문에 식물명이 직접 들어 있음 (+ 이름 길이 가산)
SCORE_QUERY_EXTERNAL = 95.0     # 질문 속 식물명이 DB에는 없지만 답변에서 식물명으로 확인됨 → 외부 이미지 검색
SCORE_DOC_IN_ANSWER = 90.0      # 검색 문서 식물이고 답변에도 언급됨 (추천 시 실제 추천된 식물)
SCORE_DETECTED = 80.0           # 파이프라인이 감지한 식물(이전 대화 포함)
SCORE_PLANT_INFO = 70.0
SCORE_DOC_ONLY = 60.0           # 검색 문서에는 있으나 답변에는 언급되지 않음
SCORE_ANSWER_BASE = 10.0        # 답변 본문에서만 발견 (최후 보조 수단, 최대 약 28점)

# '우리나라 국화', '나라꽃 무궁화' 처럼 상징 표현으로만 쓰인 언급은 식물 자체를 가리키는 것이 아니므로 제외합니다.
_SYMBOLIC_PREFIX = r"(?:우리\s*나라|나라|국가|대한민국|한국)\s*(?:의\s*)?"

_BOLD_RE = re.compile(r"\*\*([^*\n]{1,40}?)\*\*")
_PLANT_CUES = ("식물", "관엽", "화초", "꽃", "나무", "잎", "줄기", "뿌리", "재배", "키우", "햇빛", "물주기", "광도", "분갈이")
_LABEL_SUFFIXES = (
    "주기", "관리", "방법", "요약", "이유", "주의사항", "안전성", "독성", "광도",
    "환경", "배치", "특징", "증상", "원인", "정보", "요구도", "난이도", "팁",
)


def _only_symbolic_mentions(token: str, text: str) -> bool:
    """token이 본문에서 '우리나라 국화'처럼 상징 문맥으로만 쓰였는지 확인합니다."""
    total = text.count(token)
    if total == 0:
        return False
    symbolic = len(re.findall(_SYMBOLIC_PREFIX + re.escape(token), text))
    return symbolic >= total


def _match_query_plants(user_query: str, plants_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """질문에 직접 등장한 식물을 모두 찾습니다. (긴 이름 우선, 긴 이름에 포함된 짧은 이름은 제외)"""
    q_lower = str(user_query or "").lower()
    if not q_lower.strip() or plants_df is None or plants_df.empty:
        return []

    by_name: Dict[str, Dict[str, Any]] = {}
    for _, row in plants_df.iterrows():
        name = str(row.get("plant_name_ko", "")).strip()
        if len(name) >= 2 and name.lower() in q_lower and name.lower() not in by_name:
            by_name[name.lower()] = row.to_dict()

    hits: List[Dict[str, Any]] = []
    masked = q_lower
    for name in sorted(by_name, key=len, reverse=True):
        if name in masked:  # 이미 선택된 더 긴 이름의 일부로만 등장하면 제외
            hits.append(by_name[name])
            masked = masked.replace(name, " ")

    if not hits:  # 정식명 매칭이 없으면 별칭 매칭(모호하면 선택하지 않음)
        alias_rec = match_plant_record(user_query, plants_df)
        if alias_rec:
            hits.append(alias_rec)
    return hits


def _guess_query_plant_name(user_query: str, answer_text: str) -> Optional[str]:
    """
    질문의 식물명이 식물 DB에 없을 때, 답변의 '첫 번째 식물명 후보(굵은 글씨)'가 질문에도 있으면 그 이름을 사용합니다.
    식물 관련 답변이 아니거나 '**물주기**' 같은 항목 제목이면 후보에서 제외합니다.
    """
    query = str(user_query or "")
    answer = str(answer_text or "")
    if sum(answer.count(cue) for cue in _PLANT_CUES) < 2:
        return None
    for m in _BOLD_RE.finditer(answer):
        term = re.sub(r"\(.*?\)", "", m.group(1)).strip()
        if not re.fullmatch(r"[가-힣]{2,12}", term):
            continue
        if term.endswith(_LABEL_SUFFIXES):
            continue
        return term if term in query else None
    return None


def find_mentioned_plants(
    answer_text: str,
    user_query: str,
    retrieved_docs: List[Dict[str, Any]],
    plants_df: pd.DataFrame,
    detected_plant: Optional[str] = None,
    plant_info: Optional[Dict[str, Any]] = None,
    max_plants: int = 3,
    allow_query_name_fallback: bool = False,
) -> List[Dict[str, Any]]:
    """
    이미지를 가져올 식물을 점수제로 고릅니다.
    사용자 질문에 식물명이 있으면 가장 높은 점수를 주고, 답변 본문에서만 발견된 이름은 최후 보조 수단으로만 사용합니다.
    """
    candidates: Dict[Any, Dict[str, Any]] = {}

    def _add(rec: Optional[Dict[str, Any]], score: float, reason: str) -> None:
        if not rec:
            return
        rid = rec.get("master_id") or rec.get("plant_name_ko")
        if not rid:
            return
        prev = candidates.get(rid)
        if prev is None or score > prev["score"]:
            candidates[rid] = {"score": score, "rec": rec, "reason": reason}

    try:
        ans_raw = str(answer_text or "")
        ans_lower = ans_raw.lower()

        # 1) 사용자 질문 속 식물명 (가장 높은 점수, 긴 이름일수록 가산)
        query_hits = _match_query_plants(user_query, plants_df)
        for rec in query_hits:
            _add(rec, SCORE_QUERY_NAME + min(len(str(rec.get("plant_name_ko", ""))), 20) * 0.1, "query")

        # 1-b) 질문의 식물명이 DB에 없으면: 답변 첫 굵은 식물명이 질문에도 있을 때 외부 이미지 검색 대상으로 사용
        if not query_hits and allow_query_name_fallback:
            guessed = _guess_query_plant_name(user_query, ans_raw)
            if guessed:
                _add(
                    {"plant_name_ko": guessed, "master_id": f"external::{guessed}", "scientific_name": "", "image_url": ""},
                    SCORE_QUERY_EXTERNAL,
                    "query_external",
                )

        # 2) 검색 문서 식물: 답변에도 언급된 식물(=실제 추천·설명된 식물)에 가산점
        for idx, d in enumerate(retrieved_docs or []):
            if d.get("type") in {"plant_recommend", "plant_care"} and d.get("name"):
                rec = match_plant_record(d["name"], plants_df)
                if rec:
                    name = str(rec.get("plant_name_ko") or "").strip().lower()
                    in_answer = bool(name) and name in ans_lower
                    _add(rec, (SCORE_DOC_IN_ANSWER if in_answer else SCORE_DOC_ONLY) - idx * 0.1, "doc")

        # 3) 파이프라인이 감지한 식물
        if detected_plant:
            _add(match_plant_record(detected_plant, plants_df), SCORE_DETECTED, "detected")
        if isinstance(plant_info, dict) and plant_info.get("plant_name_ko"):
            _add(plant_info, SCORE_PLANT_INFO, "plant_info")

        # 4) 답변 본문에서만 발견된 식물: 위 단계에서 아무것도 못 찾았을 때만 사용 (상징 표현 '우리나라 국화'는 제외)
        has_strong = any(c["reason"] != "answer" for c in candidates.values())
        if not has_strong and plants_df is not None and not plants_df.empty:
            for _, row in plants_df.iterrows():
                tokens = " | ".join([
                    str(row.get("plant_name_ko", "")),
                    str(row.get("search_aliases_normalized", "")),
                ]).split("|")
                best = 0.0
                for token in tokens:
                    t = token.strip().lower()
                    if len(t) < 2 or t in {"none", "nan"}:
                        continue
                    count = ans_lower.count(t)
                    if count == 0 or _only_symbolic_mentions(t, ans_lower):
                        continue
                    score = (
                        SCORE_ANSWER_BASE
                        + min(count, 5) * 2
                        + (5 if ans_lower.find(t) < 80 else 0)
                        + min(len(t), 10) * 0.1
                    )
                    best = max(best, score)
                if best:
                    _add(row.to_dict(), best, "answer")
    except Exception as exc:
        logger.warning("언급 식물 탐색 중 오류: %s", exc)

    ranked = sorted(candidates.values(), key=lambda c: c["score"], reverse=True)[:max_plants]
    logger.info(
        "이미지 후보 점수(query=%r): %s",
        user_query,
        [(c["rec"].get("plant_name_ko"), round(c["score"], 1), c["reason"]) for c in ranked],
    )
    return [c["rec"] for c in ranked]


async def _single_tavily_image_query(query: str, tavily_tool: TavilySearch) -> Optional[str]:
    try:
        try:
            raw = await _invoke_tavily_async(tavily_tool, {"query": query, "include_images": True})
        except TypeError:
            raw = await _invoke_tavily_async(tavily_tool, {"query": query})
    except Exception as exc:
        logger.warning("외부 식물 이미지 쿼리 실패(%s): %s", query, exc)
        return None

    if isinstance(raw, dict):
        imgs = raw.get("images", [])
        if isinstance(imgs, list):
            for im in imgs:
                if isinstance(im, str) and is_valid_url(im):
                    return im.strip()
                if isinstance(im, dict) and is_valid_url(im.get("url", "")):
                    return im["url"].strip()

        for r in raw.get("results", []):
            if isinstance(r, dict):
                for field in ["image_url", "image", "thumbnail", "url"]:
                    cand = str(r.get(field, "")).strip()
                    if field != "url" and is_valid_url(cand):
                        return cand
                    if field == "url" and is_likely_image_url(cand):
                        return cand
    return None


async def search_external_plant_image_async(
    plant_name: str,
    scientific_name: str,
    tavily_tool: TavilySearch,
) -> Optional[Dict[str, str]]:
    """DB에 image_url이 없을 때 TavilySearch로 외부 식물 이미지 URL을 조회합니다."""
    queries = [
        f"{plant_name} {scientific_name} 식물 사진 이미지".strip(),
        f"{plant_name} 실내식물 사진".strip(),
    ]
    for q in queries:
        if not q:
            continue
        found_url = await _single_tavily_image_query(q, tavily_tool)
        if found_url:
            return {
                "plant_name": plant_name,
                "image_url": found_url,
                "source": "external_web",
                "source_label": "외부 웹 검색(Tavily)",
            }
    return None


async def resolve_plant_images(
    answer_text: str,
    user_query: str,
    retrieved_docs: List[Dict[str, Any]],
    plants_df: pd.DataFrame,
    tavily_tool: TavilySearch,
    detected_plant: Optional[str] = None,
    plant_info: Optional[Dict[str, Any]] = None,
    max_plants: int = 3,
    allow_query_name_fallback: bool = False,
) -> List[Dict[str, str]]:
    """언급된 식물에 대해 내부 DB 이미지를 우선 사용하고 누락분만 외부 검색합니다."""
    if not answer_text:
        return []

    mentioned_plants = find_mentioned_plants(
        answer_text=answer_text,
        user_query=user_query,
        retrieved_docs=retrieved_docs,
        plants_df=plants_df,
        detected_plant=detected_plant,
        plant_info=plant_info,
        max_plants=max_plants,
        allow_query_name_fallback=allow_query_name_fallback,
    )
    logger.info(
        "이미지 탐색 대상 식물(query=%r): %s",
        user_query,
        [p.get("plant_name_ko") or p.get("plant_name_en") for p in mentioned_plants],
    )

    plant_images: List[Dict[str, str]] = []
    missing_targets: List[tuple[str, str]] = []

    for p in mentioned_plants:
        p_name = str(p.get("plant_name_ko") or p.get("plant_name_en") or "식물").strip()
        sci_name = str(p.get("scientific_name") or "").strip()
        db_img = str(p.get("image_url") or "").strip()

        if is_valid_url(db_img):
            logger.info("내부 DB 이미지 사용(%s): %s", p_name, db_img)
            plant_images.append({
                "plant_name": p_name,
                "image_url": db_img,
                "source": "internal_db",
                "source_label": "통합 식물 DB(image_url)",
            })
        else:
            missing_targets.append((p_name, sci_name))

    if missing_targets and tavily_tool is not None:
        ext_results = await asyncio.gather(
            *[
                search_external_plant_image_async(p_name, sci_name, tavily_tool)
                for p_name, sci_name in missing_targets
            ],
            return_exceptions=True,
        )
        for ext in ext_results:
            if isinstance(ext, dict) and ext.get("image_url"):
                logger.info("외부 이미지 확보(%s): %s", ext.get("plant_name"), ext.get("image_url"))
                plant_images.append(ext)
            elif isinstance(ext, Exception):
                logger.warning("외부 이미지 병렬 조회 예외: %s", ext)

    logger.info("최종 반환 plant_images 수: %d", len(plant_images))
    return plant_images
