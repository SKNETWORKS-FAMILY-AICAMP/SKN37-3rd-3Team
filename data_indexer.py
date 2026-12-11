import asyncio
import logging
import os
from typing import Any, Dict, List

import chromadb
import pandas as pd
from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger("plant_housekeeper.indexer")


def load_integrated_plants_master(master_csv_path: str) -> pd.DataFrame:
    """통합 식물 마스터 CSV를 읽고 불리언/독성/이미지 컬럼을 정규화합니다."""
    if not os.path.exists(master_csv_path):
        raise FileNotFoundError(f"통합 식물 마스터 CSV 파일을 찾을 수 없습니다: {master_csv_path}")

    df = pd.read_csv(master_csv_path, keep_default_na=False, encoding="utf-8-sig")
    df = df.apply(lambda col: col.map(
        lambda x: "" if str(x).strip().casefold() in {"none", "nan", "<na>"} else str(x).strip()
    ))

    bool_cols = ["is_low_light", "is_easy_care", "is_frost_hardy", "is_trailing"]
    for bcol in bool_cols:
        if bcol in df.columns:
            df[bcol] = df[bcol].map(lambda v: str(v).strip().lower() == "true")

    if "toxic_status" not in df.columns:
        df["toxic_status"] = "unknown"
    else:
        df["toxic_status"] = df["toxic_status"].replace("", "unknown")

    if "image_url" not in df.columns:
        df["image_url"] = ""

    return df


def _safe_read_csv(csv_path: str, label: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{label} CSV 파일을 찾을 수 없습니다: {csv_path}")
    return pd.read_csv(csv_path, keep_default_na=False, encoding="utf-8-sig")


def _clean(value: Any, default: str = "") -> str:
    """None/NaN 문자열과 공백을 Chroma에 넣지 않도록 정리합니다."""
    if value is None:
        return default
    text = str(value).strip()
    return default if not text or text.casefold() in {"none", "nan", "<na>"} else text


async def _embed_and_add_batch(
    collection,
    embedder: OpenAIEmbeddings,
    ids: List[str],
    docs: List[str],
    metas: List[Dict[str, Any]],
    batch_size: int = 32,
    col_label: str = "collection",
    delay_sec: float = 0.6,
    max_retries: int = 4,
):
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        batch_ids = ids[start:end]
        batch_docs = docs[start:end]
        batch_metas = metas[start:end]

        for attempt in range(max_retries):
            try:
                if hasattr(embedder, "aembed_documents"):
                    embs = await embedder.aembed_documents(batch_docs)
                else:
                    embs = await asyncio.to_thread(embedder.embed_documents, batch_docs)

                await asyncio.to_thread(
                    collection.add,
                    ids=batch_ids,
                    documents=batch_docs,
                    embeddings=embs,
                    metadatas=batch_metas,
                )
                break
            except Exception as exc:
                if attempt == max_retries - 1:
                    logger.exception("[%s] 배치(%d~%d) 임베딩/저장 최종 실패: %s", col_label, start, end, exc)
                    raise
                wait_time = (2 ** attempt) + 1.0
                logger.warning(
                    "[%s] 배치(%d~%d) 재시도(%d/%d) %.1f초 대기: %s",
                    col_label, start, end, attempt + 1, max_retries - 1, wait_time, exc,
                )
                await asyncio.sleep(wait_time)

        if delay_sec > 0 and end < len(ids):
            await asyncio.sleep(delay_sec)


async def index_collections_to_chroma_async(
    master_plants_df: pd.DataFrame,
    pests_csv_path: str,
    diseases_csv_path: str,
    persist_dir: str = "./chroma_plant_housekeeper_db",
    embedding_model: str = "text-embedding-3-small",
    batch_size: int = 32,
    delay_sec: float = 0.6,
    force_recreate: bool = False,
):
    """식물(plants), 해충(pests), 병해(diseases) ChromaDB 컬렉션을 준비하고 인덱싱합니다."""
    client = await asyncio.to_thread(chromadb.PersistentClient, path=persist_dir)
    ef = OpenAIEmbeddings(model=embedding_model, max_retries=4)

    async def _prepare_collection(name: str, expected_count: int):
        existing = await asyncio.to_thread(lambda: [c.name for c in client.list_collections()])
        if force_recreate and name in existing:
            await asyncio.to_thread(client.delete_collection, name)
            existing.remove(name)

        if name in existing:
            col = await asyncio.to_thread(client.get_collection, name)
            cnt = await asyncio.to_thread(col.count)
            if cnt > 0 and (force_recreate or cnt >= expected_count):
                logger.info("기존 '%s' 컬렉션 재사용 (문서 수: %d)", name, cnt)
                return col, False
            await asyncio.to_thread(client.delete_collection, name)

        col = await asyncio.to_thread(
            client.create_collection,
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
        return col, True

    p_ids, p_docs, p_metas = [], [], []
    for i, r in master_plants_df.iterrows():
        doc_id = _clean(r.get("master_id")) or f"plant_{i+1:04d}"
        document = _clean(r.get("rag_context_chunk"))
        if not document:
            continue
        p_ids.append(doc_id)
        p_docs.append(document)
        data_source = _clean(r.get("data_source"))
        source_name = {
            "nongsaro_only": "농촌진흥청 농사로",
            "grovia_only": "Grovia 반려동물 식물 안전 자료",
            "nongsaro+grovia": "농촌진흥청 농사로 · Grovia/ASPCA",
        }.get(data_source, "농촌진흥청 농사로 · Grovia/ASPCA")
        p_metas.append({
            "master_id": doc_id,
            "data_source": data_source,
            "source_name": source_name,
            "source_urls": "|".join(filter(None, [_clean(r.get("grovia_ko_url")), _clean(r.get("aspca_url"))])),
            "plant_name_ko": _clean(r.get("plant_name_ko")),
            "scientific_name": _clean(r.get("scientific_name")),
            "toxic_status": _clean(r.get("toxic_status"), "unknown"),
            "light_level": _clean(r.get("light_level")),
            "water_requirement": _clean(r.get("water_requirement")),
            "care_level": _clean(r.get("care_level")),
            "care_pests": _clean(r.get("care_pests")),
            "image_url": _clean(r.get("image_url")),
            "is_low_light": bool(r.get("is_low_light", False)),
            "is_easy_care": bool(r.get("is_easy_care", False)),
            "is_frost_hardy": bool(r.get("is_frost_hardy", False)),
            "is_trailing": bool(r.get("is_trailing", False)),
        })

    plants_col, need_plants_index = await _prepare_collection("plants", len(p_ids))
    if need_plants_index:
        await _embed_and_add_batch(plants_col, ef, p_ids, p_docs, p_metas, batch_size, "plants", delay_sec)

    pest_df = await asyncio.to_thread(_safe_read_csv, pests_csv_path, "해충(pests)")
    pe_ids, pe_docs, pe_metas = [], [], []
    for i, r in pest_df.iterrows():
        doc_id = _clean(r.get("document_id")) or f"pest_{i+1:06d}"
        document = _clean(r.get("rag_context_chunk"))
        if not document:
            continue
        pe_ids.append(doc_id)
        pe_docs.append(document)
        pe_metas.append({
            "document_id": doc_id,
            "collection_name": "pests",
            "crop_name": _clean(r.get("crop_name")),
            "pest_name_ko": _clean(r.get("pest_name_ko")),
            "pest_order": _clean(r.get("pest_order")),
            "source_name": _clean(r.get("source_name"), "농촌진흥청 NCPMS"),
            "source_record_id": _clean(r.get("source_record_id")),
        })

    pests_col, need_pests_index = await _prepare_collection("pests", len(pe_ids))
    if need_pests_index:
        await _embed_and_add_batch(pests_col, ef, pe_ids, pe_docs, pe_metas, batch_size, "pests", delay_sec)

    dis_df = await asyncio.to_thread(_safe_read_csv, diseases_csv_path, "병해(diseases)")
    d_ids, d_docs, d_metas = [], [], []
    for i, r in dis_df.iterrows():
        doc_id = _clean(r.get("document_id")) or f"disease_{i+1:06d}"
        document = _clean(r.get("rag_context_chunk"))
        if not document:
            continue
        d_ids.append(doc_id)
        d_docs.append(document)
        d_metas.append({
            "document_id": doc_id,
            "collection_name": "diseases",
            "crop_name": _clean(r.get("crop_name")),
            "disease_name_ko": _clean(r.get("disease_name_ko")),
            "pathogen_name": _clean(r.get("pathogen_name")),
            "source_name": _clean(r.get("source_name"), "농촌진흥청 NCPMS"),
            "source_record_id": _clean(r.get("source_record_id")),
        })

    diseases_col, need_diseases_index = await _prepare_collection("diseases", len(d_ids))
    if need_diseases_index:
        await _embed_and_add_batch(diseases_col, ef, d_ids, d_docs, d_metas, batch_size, "diseases", delay_sec)

    return plants_col, pests_col, diseases_col
