from __future__ import annotations
from rag_graph import TRUSTED_DOMAINS, ask_as_user_async, build_housekeeper_graph  # noqa: E402

import asyncio
import base64
import concurrent.futures
import json
import logging
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import chromadb
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_tavily import TavilySearch

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
load_dotenv(PROJECT_DIR / ".env")

from config import is_valid_url, load_env_from_path  # noqa: E402
from data_indexer import load_integrated_plants_master  # noqa: E402
from history_store import UserHistoryStore  # noqa: E402
from rag_graph import ask_as_user_async, build_housekeeper_graph  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("plant_housekeeper_streamlit")
st.set_page_config(page_title="우리집 식물집사", page_icon="🌿", layout="wide")

DATA_DIR = PROJECT_DIR / "data" / "raw"
HISTORY_DIR = Path(os.getenv("CHAT_HISTORY_DIR", str(PROJECT_DIR / "data" / "user_chat_histories")))
if not HISTORY_DIR.is_absolute():
    HISTORY_DIR = (PROJECT_DIR / HISTORY_DIR).resolve()
PLANTS_CSV = DATA_DIR / "plants_통합_마스터_DB.csv"
PESTS_CSV = DATA_DIR / "ncpms_all_pest_detail_전처리_DB.csv"
DISEASES_CSV = DATA_DIR / "ncpms_all_sick_detail_전처리_DB.csv"
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", "./chroma_db"))
if not CHROMA_DIR.is_absolute():
    CHROMA_DIR = (PROJECT_DIR / CHROMA_DIR).resolve()

history_store = UserHistoryStore(history_dir=str(HISTORY_DIR), max_turns=30)


@st.cache_data(show_spinner=False)
def load_plant_master():
    return load_integrated_plants_master(str(PLANTS_CSV))


@st.cache_resource(show_spinner=False)
def init_housekeeper_resources():
    load_env_from_path(str(PROJECT_DIR / ".env"))
    missing_files = [p.name for p in (PLANTS_CSV, PESTS_CSV, DISEASES_CSV) if not p.is_file()]
    if missing_files:
        raise FileNotFoundError(f"필수 데이터 CSV가 없습니다: {', '.join(missing_files)}")
    if not CHROMA_DIR.is_dir():
        raise FileNotFoundError("벡터 DB가 없습니다. `python scripts/build_vector_db.py --rebuild`를 먼저 실행해 주세요.")

    master_df = load_plant_master()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        collections = {name: client.get_collection(name) for name in ("plants", "pests", "diseases")}
    except Exception as exc:
        raise RuntimeError("plants, pests, diseases 컬렉션을 찾지 못했습니다. 벡터 DB를 구축해 주세요.") from exc
    counts = {name: collection.count() for name, collection in collections.items()}
    if any(count == 0 for count in counts.values()):
        raise RuntimeError(f"비어 있는 컬렉션이 있습니다: {counts}")

    embedder = OpenAIEmbeddings(
        model="text-embedding-3-small",
        max_retries=4,
    )
    llm = ChatOpenAI(model="gpt-6-luna", max_retries=3)
    tavily_tool = TavilySearch(
    max_results=5,
    include_images=True,
    include_domains=TRUSTED_DOMAINS,
)
    graph = build_housekeeper_graph(
        plants_df=master_df,
        plants_collection=collections["plants"],
        pests_collection=collections["pests"],
        diseases_collection=collections["diseases"],
        embedder=embedder,
        llm=llm,
        tavily_tool=tavily_tool,
        similarity_threshold=0.25,
        metadata_matched_threshold=0.12,
    )
    return graph, master_df, counts


def run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


def valid_conversation_id(value: Any) -> str:
    try:
        return uuid.UUID(str(value)).hex
    except (ValueError, TypeError, AttributeError):
        return uuid.uuid4().hex


def _extract_names_by_column(
    lower_answer: str,
    plants_df,
    column: str,
    *,
    case_insensitive_word_boundary: bool = False,
) -> list[str]:
    """지정된 컬럼의 이름들이 답변 텍스트에 등장하는지 길이순으로 검사합니다."""
    if column not in plants_df.columns:
        return []

    raw_values = {
        str(val).strip()
        for val in plants_df[column].dropna()
        if str(val).strip() and str(val).strip().casefold() not in {"none", "nan"}
    }
    ordered = sorted(raw_values, key=len, reverse=True)
    matched_names: list[str] = []

    for candidate in ordered:
        needle = candidate.casefold()
        if case_insensitive_word_boundary:
            pattern = rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])"
            is_match = bool(re.search(pattern, lower_answer))
        else:
            is_match = needle in lower_answer

        if is_match and candidate not in matched_names:
            matched_names.append(candidate)

    return matched_names


def plant_mentions(messages: list[dict[str, Any]], plants_df) -> list[str]:
    """첫 답변에서 plant_name_ko -> plant_name_en -> scientific_name 순으로 이름을 찾습니다."""
    if not messages or plants_df is None or getattr(plants_df, "empty", True):
        return []

    first_assistant_msg = next(
        (str(m.get("content", "")).strip() for m in messages if m.get("role") == "assistant"),
        "",
    )
    if not first_assistant_msg:
        return []

    lower_answer = first_assistant_msg.casefold()

    # 1순위: plant_name_ko
    ko_matches = _extract_names_by_column(lower_answer, plants_df, "plant_name_ko")
    if ko_matches:
        return ko_matches

    # 2순위: plant_name_en
    en_matches = _extract_names_by_column(
        lower_answer,
        plants_df,
        "plant_name_en",
        case_insensitive_word_boundary=True,
    )
    if en_matches:
        return en_matches

    # 3순위: scientific_name
    sci_matches = _extract_names_by_column(
        lower_answer,
        plants_df,
        "scientific_name",
        case_insensitive_word_boundary=True,
    )
    if sci_matches:
        return sci_matches

    return []


def conversation_title(history: list[dict[str, Any]], plants_df, fallback: str = "채팅방") -> str:
    """우선순위에 따라 대화 제목을 결정하고, 없으면 '채팅방'을 반환합니다."""
    mentioned = plant_mentions(history, plants_df)
    if mentioned:
        return mentioned[0]
    return fallback


def current_plant(history: list[dict[str, Any]], plants_df) -> str | None:
    mentions = plant_mentions(history, plants_df)
    return mentions[0] if mentions else None


def clean_answer(answer: str) -> str:
    return "\n".join(
        line for line in str(answer or "").splitlines()
        if not line.strip().startswith("[출처]")
        and not line.strip().startswith("출처:")
        and not line.strip().startswith("(출처:")
    ).strip()


def _classify_source(item: dict[str, Any]) -> str:
    """출처 항목을 'internal' 또는 'external'로 판별합니다."""
    label = str(item.get("label") or "").strip()
    url = str(item.get("url") or "").strip()
    raw_kind = " ".join(
        str(item.get(k) or "").strip().lower()
        for k in ("type", "source_type", "origin", "kind", "category", "source")
    )

    if any(token in raw_kind for token in ("internal", "내부", "db", "chroma", "ncpms", "마스터")):
        return "internal"
    if any(token in raw_kind for token in ("external", "외부", "web", "웹", "tavily", "인터넷")):
        return "external"

    if "외부" in label or "tavily" in label.lower() or "웹 검색" in label:
        return "external"
    if "내부" in label or "ncpms" in label.lower() or "마스터 db" in label.lower():
        return "internal"

    if url.startswith(("http://", "https://")):
        return "external"
    return "internal"


def render_sources(sources: list[dict[str, Any]]) -> None:
    sources = [
        item for item in (sources or [])
        if str(item.get("label") or "").strip() or str(item.get("url") or "").strip()
    ]
    if not sources:
        return

    internal_count = sum(1 for item in sources if _classify_source(item) == "internal")
    external_count = len(sources) - internal_count
    expander_title = f"[출처] 내부 {internal_count}건 / 외부 {external_count}건"

    with st.expander(expander_title, icon=":material/library_books:"):
        for idx, item in enumerate(sources, 1):
            label = str(item.get("label") or "참고 자료").strip()
            url = str(item.get("url") or "").strip()
            dist = item.get("distance", "")
            # snippet = str(item.get("snippet") or "").strip()
            dist_badge = f" (거리: `{dist}`)" if dist != "" else ""
            if url and is_valid_url(url):
                st.markdown(f"- `[{idx}]` [{label}]({url}){dist_badge}")
            else:
                st.markdown(f"- `[{idx}]` {label}{dist_badge}")
            # if snippet:
            #     st.caption(snippet[:220] + ("..." if len(snippet) > 220 else ""))


def render_images(images: list[dict[str, str]]) -> None:
    valid = [item for item in images if is_valid_url(item.get("image_url", ""))]
    if not valid:
        return
    st.markdown("**식물 이미지**")
    cols = st.columns(min(3, len(valid)))
    for index, item in enumerate(valid[:3]):
        with cols[index % len(cols)]:
            img_col, _ = st.columns([1, 1])
            with img_col:
                caption = f"{item.get('plant_name', '식물')} · {item.get('source_label', '')}"
                try:
                    st.image(item["image_url"], caption=caption, width="stretch")
                except Exception as exc:
                    logger.info("식물 이미지 표시 실패(%s): %s", item.get("plant_name", "식물"), type(exc).__name__)
                    st.caption(f"{caption} · 이미지 주소: {item['image_url']}")


def render_turns(history: list[dict[str, Any]]) -> None:
    turns: list[list[dict[str, Any]]] = []
    pending: list[dict[str, Any]] = []
    for message in history:
        if message.get("role") == "user":
            if pending:
                turns.append(pending)
            pending = [message]
        elif pending:
            pending.append(message)
            turns.append(pending)
            pending = []
    if pending:
        turns.append(pending)

    for turn_idx, turn in enumerate(turns):
        for msg_idx, message in enumerate(turn):
            if message.get("role") == "user":
                with st.container(key=f"user_msg_wrap_{turn_idx}_{msg_idx}"):
                    with st.chat_message("user", avatar=":material/face:"):
                        st.markdown(str(message.get("content", "")))
            else:
                with st.chat_message("assistant", avatar=":material/eco:"):
                    st.markdown(clean_answer(str(message.get("content", ""))))
                    render_images(message.get("images", []))
                    render_sources(message.get("sources", []))


FAQ_ITEMS = [
    ("🍂 잎 끝이 갈색으로 변색", "잎 끝이 갈색으로 변색되었어. 가능한 원인과 확인할 점을 알려줘."),
    ("🟡 잎이 노랗게 마름", "잎이 노랗게 변하고 말라가. 원인과 확인 방법을 알려줘."),
    ("🐛 해충 발견", "잎 뒷면에 작은 벌레가 보여. 어떤 해충일 수 있는지 알려줘."),
    ("🥀 줄기·잎이 시듦", "식물이 축 처졌어. 원인 후보와 점검할 점을 알려줘."),
    ("💧 물주기 방법", "물은 언제, 어느 정도 주면 돼?"),
    ("🪴 분갈이 시기", "분갈이는 언제 하고 어떻게 해야 해?"),
    ("🐾 반려동물 안전", "반려동물에게 안전한 식물인지 확인해줘."),
]


def store_faq_without_plant(conversation_id: str, faq: str) -> None:
    question = faq
    answer = "어떤 식물을 말씀하시는 건가요? 식물 이름을 적어 주시면 해당 식물의 관리 자료와 병해충 정보를 찾아 답변할게요."
    history_store.append_turn(conversation_id, question, answer, assistant_sources=[])


def select_conversation(conversation_id: str) -> None:
    st.session_state["active_conversation_id"] = conversation_id
    st.session_state["renaming_id"] = None
    st.session_state["confirm_delete_id"] = None
    st.session_state["scroll_to_bottom"] = True
    st.query_params["conversation"] = conversation_id


def start_new_conversation() -> None:
    conversation_id = uuid.uuid4().hex
    st.session_state["active_conversation_id"] = conversation_id
    st.session_state["renaming_id"] = None
    st.session_state["confirm_delete_id"] = None
    st.query_params["conversation"] = conversation_id


def process_question(conversation_id: str, question: str, graph, allow_plant_prompt: bool = False) -> None:
    history = history_store.load_history(conversation_id)
    plant_df = load_plant_master()
    if allow_plant_prompt and not current_plant(history, plant_df):
        store_faq_without_plant(conversation_id, question)
        return
    with st.spinner("내부 자료를 먼저 검색하고 답변을 준비하고 있어요..."):
        result = run_async(
            ask_as_user_async(
                app=graph,
                history_store=history_store,
                user_id=conversation_id,
                user_query=question,
                reset_seq=0,
            )
        )
    if result.get("error_message"):
        logger.warning("질문 처리 중 예외(%s)", result.get("error_message"))


# --------------------------------------------------------------------------
# 대화 이력 보조 저장소(제목 수정 · 삭제) / 테마 / 레이아웃
# --------------------------------------------------------------------------
CHAT_META_PATH = HISTORY_DIR.parent / f"{HISTORY_DIR.name}_meta.json"
MAX_CUSTOM_TITLE_LEN = 40


def load_chat_meta() -> dict[str, Any]:
    try:
        data = json.loads(CHAT_META_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    titles = data.get("titles")
    return {"titles": {str(k): str(v) for k, v in titles.items()} if isinstance(titles, dict) else {}}


def save_chat_meta(meta: dict[str, Any]) -> None:
    try:
        CHAT_META_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = CHAT_META_PATH.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(CHAT_META_PATH)
    except OSError as exc:
        logger.warning("대화 메타 저장 실패: %s", type(exc).__name__)


def purge_conversation(conversation_id: str) -> bool:
    """대화 이력 파일을 삭제하고, 실제로 사라졌는지 반환합니다."""
    history_store.clear_history(conversation_id)
    return not (HISTORY_DIR / f"{conversation_id}.json").exists()


def save_conversation_title(conversation_id: str, new_title: str) -> None:
    title = " ".join(str(new_title or "").split())[:MAX_CUSTOM_TITLE_LEN]
    meta = load_chat_meta()
    if title:
        meta["titles"][conversation_id] = title
    else:
        meta["titles"].pop(conversation_id, None)
    save_chat_meta(meta)


def cancel_item_action() -> None:
    st.session_state["renaming_id"] = None
    st.session_state["confirm_delete_id"] = None


def start_rename(conversation_id: str) -> None:
    st.session_state["renaming_id"] = conversation_id
    st.session_state["confirm_delete_id"] = None
    st.session_state.pop(f"rename_input_{conversation_id}", None)


def request_delete(conversation_id: str) -> None:
    st.session_state["confirm_delete_id"] = conversation_id
    st.session_state["renaming_id"] = None


def delete_conversation_item(conversation_id: str) -> None:
    removed = purge_conversation(conversation_id)
    cancel_item_action()
    if not removed:
        st.toast("대화를 삭제하지 못했어요. 파일이 사용 중인지 확인해 주세요.", icon="⚠️")
        return
    meta = load_chat_meta()
    if meta["titles"].pop(conversation_id, None) is not None:
        save_chat_meta(meta)
    if st.session_state.get("active_conversation_id") == conversation_id:
        start_new_conversation()


def render_conversation_item(
    item: dict[str, Any],
    active_id: str,
    plants_df,
    custom_titles: dict[str, str],
) -> None:
    cid = item["user_id"]
    chat_history = history_store.load_history(cid)
    title = custom_titles.get(cid) or conversation_title(chat_history, plants_df, item["first_question"])
    selected = cid == active_id
    card_key = f"conv_card_active_{cid}" if selected else f"conv_card_idle_{cid}"

    with st.container(key=card_key):
        if st.session_state.get("renaming_id") == cid:
            with st.form(f"rename_form_{cid}", border=False, clear_on_submit=False):
                new_title = st.text_input(
                    "대화 제목",
                    value=title,
                    max_chars=MAX_CUSTOM_TITLE_LEN,
                    key=f"rename_input_{cid}",
                    label_visibility="collapsed",
                )
                save_col, cancel_col = st.columns(2)
                with save_col:
                    saved = st.form_submit_button("저장", type="primary", width="stretch", icon=":material/check:")
                with cancel_col:
                    cancelled = st.form_submit_button("취소", width="stretch", icon=":material/close:")
            if saved:
                save_conversation_title(cid, new_title)
                cancel_item_action()
                st.rerun()
            elif cancelled:
                cancel_item_action()
                st.rerun()
            return

        if st.session_state.get("confirm_delete_id") == cid:
            st.caption(f"'{title}' 대화를 삭제할까요?")
            yes_col, no_col = st.columns(2)
            with yes_col:
                st.button(
                    "삭제",
                    key=f"delete_yes_{cid}",
                    type="primary",
                    icon=":material/delete:",
                    width="stretch",
                    on_click=delete_conversation_item,
                    args=(cid,),
                )
            with no_col:
                st.button("취소", key=f"delete_no_{cid}", width="stretch", on_click=cancel_item_action)
            return

        title_col, edit_col, delete_col = st.columns([6, 1.1, 1.1], gap="small", vertical_alignment="center")
        with title_col:
            st.button(
                f"🌿 {title}" if selected else title,
                key=f"conversation_{cid}",
                type="tertiary",
                width="stretch",
                on_click=select_conversation,
                args=(cid,),
            )
        with edit_col:
            st.button(":material/edit:", key=f"rename_{cid}", type="tertiary", help="제목 수정", on_click=start_rename, args=(cid,))
        with delete_col:
            st.button(":material/delete:", key=f"delete_{cid}", type="tertiary", help="대화 삭제", on_click=request_delete, args=(cid,))


@st.cache_data(show_spinner=False)
def mascot_data_uri() -> str:
    try:
        raw = (PROJECT_DIR / "assets" / "plant_mascot.svg").read_bytes()
    except OSError:
        return ""
    return "data:image/svg+xml;base64," + base64.b64encode(raw).decode("ascii")


def render_hero() -> None:
    """제목 + 부제 + (제목 오른쪽 고정) 캐릭터."""
    mascot = mascot_data_uri()
    image = f'<img class="hk-mascot" src="{mascot}" alt="식물집사 캐릭터">' if mascot else ""
    st.markdown(
        '<div class="hk-hero"><div class="hk-hero-text">'
        '<div class="hk-title">🌿 우리집 식물집사</div>'
        '<div class="hk-sub">식물 추천 · 관리 가이드 · 병해충 정보 · 반려동물 안전</div>'
        f"</div>{image}</div>",
        unsafe_allow_html=True,
    )


def scroll_to_bottom() -> None:
    """최신 대화(맨 아래)가 보이도록 메인 스크롤을 내립니다."""
    script = """
<script>
// __NONCE__
const doc = window.parent.document;
const go = () => {
  const el = doc.querySelector('[data-testid="stMain"]') || doc.querySelector('section.main')
    || doc.scrollingElement || doc.documentElement;
  el.scrollTo({top: el.scrollHeight, behavior: 'auto'});
};
setTimeout(go, 120);
setTimeout(go, 500);
</script>
""".replace("__NONCE__", uuid.uuid4().hex)
    try:
        import streamlit.components.v1 as components

        components.html(script, height=0)
    except Exception as exc:  # noqa: BLE001
        logger.info("자동 스크롤 주입 실패: %s", type(exc).__name__)

def bind_enter_to_submit() -> None:
    """입력칸에서 단독 Enter 시 '질문' 버튼 클릭과 동일하게 제출하고, Shift+Enter는 줄바꿈합니다."""
    script = """
<script>
// __NONCE__
const win = window.parent;
const doc = win.document;

if (win.__hkEnterKeyHandler) {
  doc.removeEventListener('keydown', win.__hkEnterKeyHandler, true);
}

win.__hkEnterKeyHandler = (e) => {
  if (e.key !== 'Enter') return;
  if (e.isComposing || e.keyCode === 229) return;
  if (e.shiftKey) return;

  const target = e.target;
  if (!target || target.tagName !== 'TEXTAREA') return;
  const dock = target.closest('.st-key-input_dock');
  if (!dock) return;

  if (!target.value || !target.value.trim()) {
    e.preventDefault();
    return;
  }

  e.preventDefault();
  e.stopPropagation();

  const btn = dock.querySelector('[data-testid="stFormSubmitButton"] button');
  if (btn && !btn.disabled) {
    btn.click();
    return;
  }
  const form = dock.querySelector('[data-testid="stForm"]');
  if (form && typeof form.requestSubmit === 'function') {
    form.requestSubmit();
  }
};

doc.addEventListener('keydown', win.__hkEnterKeyHandler, true);
</script>
""".replace("__NONCE__", uuid.uuid4().hex)
    try:
        import streamlit.components.v1 as components

        components.html(script, height=0)
    except Exception as exc:  # noqa: BLE001
        logger.info("엔터 제출 바인딩 실패: %s", type(exc).__name__)


def sync_theme_param() -> None:
    st.query_params["theme"] = "dark" if st.session_state.get("dark_mode") else "light"


def config_color(option: str) -> str | None:
    try:
        value = st.get_option(option)
    except Exception:  # noqa: BLE001
        return None
    return str(value) if value else None


LAYOUT_CSS = """
<style>
[data-testid="stElementContainer"]:has(style),
.element-container:has(style) { display: none !important; }

:root {
    --hk-top: 4.5rem;
    --hk-side: 1.5rem;
    --hk-primary: #2e7d4f;
    --hk-primary-hover: #23633e;
    --hk-primary-text: #ffffff;
    --hk-question-bg: #eaf5ed;
    --hk-question-border: #b6d9c0;
    --hk-active-room-bg: #e3f2d5;
    --hk-active-room-border: #8ec36c;
    --hk-room-border: #d7e3da;
    --hk-room-hover-bg: #f4f9f5;
    --hk-accent-link: #1f6b40;
}

[data-testid="stMainBlockContainer"], .block-container {
    padding-top: var(--hk-top) !important;
    padding-bottom: 0 !important;
    padding-left: var(--hk-side) !important;
    padding-right: var(--hk-side) !important;
}

[data-testid="stHorizontalBlock"]:has(.st-key-main_panel) { align-items: flex-start !important; }
[data-testid="stColumn"]:has(.st-key-left_panel),
[data-testid="stColumn"]:has(.st-key-right_panel),
[data-testid="column"]:has(.st-key-left_panel),
[data-testid="column"]:has(.st-key-right_panel) {
    position: sticky;
    top: var(--hk-top);
    align-self: flex-start;
    max-height: calc(100vh - var(--hk-top) - 0.75rem);
    overflow-y: auto;
    overflow-x: hidden;
    overscroll-behavior: contain;
    scrollbar-width: thin;
}

.st-key-main_panel { min-height: calc(100vh - var(--hk-top)); }
.st-key-input_dock,
[data-testid="stLayoutWrapper"]:has(> .st-key-input_dock) {
    position: sticky;
    bottom: 0;
    margin-top: auto;
    z-index: 30;
}
.st-key-input_dock {
    background-color: var(--hk-bg);
    padding: 0.5rem 0 0.3rem;
    gap: 0.1rem !important;
    box-shadow: 0 -14px 14px -12px rgba(0, 0, 0, 0.12);
}
.st-key-status_area [data-testid="stSpinner"] { padding: 0.1rem 0.5rem; }
.st-key-scroll_anchor { position: absolute; width: 0; height: 0; overflow: hidden; }

.st-key-input_dock [data-testid="stForm"] { position: relative; padding: 0.5rem 0.6rem !important; }
.st-key-input_dock [data-testid="stForm"] [data-testid="stVerticalBlock"] { gap: 0 !important; }
.st-key-input_dock [data-baseweb="textarea"],
.st-key-input_dock [data-baseweb="base-input"] { min-height: 0 !important; height: auto !important; }
.st-key-input_dock textarea {
    height: 2.75rem !important;
    min-height: 2.75rem !important;
    padding: 0.6rem 6.5rem 0.6rem 0.9rem !important;
    resize: none !important;
}
.st-key-input_dock [data-testid="InputInstructions"] { display: none !important; }
.st-key-input_dock [data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]),
.st-key-input_dock .element-container:has([data-testid="stFormSubmitButton"]) {
    position: absolute;
    top: 50%;
    right: 1.1rem;
    transform: translateY(-50%);
    width: auto !important;
    z-index: 2;
}
.st-key-input_dock [data-testid="stFormSubmitButton"] button {
    min-height: 2.1rem;
    padding: 0 0.9rem;
    border-radius: 999px;
}

.stApp [data-testid="stBaseButton-primary"],
.stApp [data-testid="stBaseButton-primaryFormSubmit"] {
    background-color: var(--hk-primary) !important;
    border-color: var(--hk-primary) !important;
    color: var(--hk-primary-text) !important;
}
.stApp [data-testid="stBaseButton-primary"]:hover,
.stApp [data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background-color: var(--hk-primary-hover) !important;
    border-color: var(--hk-primary-hover) !important;
    color: var(--hk-primary-text) !important;
}
.stApp [data-testid="stBaseButton-primary"] *,
.stApp [data-testid="stBaseButton-primaryFormSubmit"] * {
    color: var(--hk-primary-text) !important;
}

.stApp [class*="st-key-user_msg_wrap_"] [data-testid="stChatMessage"],
.stApp [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: var(--hk-question-bg) !important;
    border: 1px solid var(--hk-question-border) !important;
}

.hk-hero { display: flex; justify-content: center; align-items: center; gap: 1rem; padding-top: 0.25rem; }
.hk-hero-text { text-align: center; }
.hk-hero .hk-title {
    margin: 0;
    font-size: clamp(1.8rem, 2.6vw, 3rem);
    font-weight: 800;
    line-height: 1.25;
}
.hk-hero .hk-sub { margin-top: 0.4rem; font-size: 0.875rem; opacity: 0.7; }
.hk-hero .hk-mascot {
    flex: none;
    height: clamp(4.8rem, 6.2vw, 7.2rem);
    width: auto;
    margin: 0 0 2rem;
    border-radius: 1rem;
}

.st-key-cond_title h3 {
    font-size: clamp(0.95rem, 1.15vw, 1.35rem) !important;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.st-key-right_panel [class*="st-key-conv_card_"] {
    border: 1px solid var(--hk-room-border);
    border-radius: 0.65rem;
    padding: 0.2rem 0.35rem;
    margin-bottom: 0.4rem;
    min-height: 2.85rem;
    display: flex;
    align-items: center;
    background-color: transparent;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}
.st-key-right_panel [class*="st-key-conv_card_"] > [data-testid="stVerticalBlock"] {
    width: 100%;
    gap: 0 !important;
}
.st-key-right_panel [class*="st-key-conv_card_"]:hover {
    background-color: var(--hk-room-hover-bg);
}
.st-key-right_panel [class*="st-key-conv_card_active_"] {
    background-color: var(--hk-active-room-bg) !important;
    border-color: var(--hk-active-room-border) !important;
}
.st-key-right_panel [class*="st-key-conv_card_active_"] [data-testid="stBaseButton-tertiary"]:first-child {
    font-weight: 700 !important;
}
.st-key-right_panel [class*="st-key-conv_card_"] [data-testid="stBaseButton-tertiary"] {
    border: none !important;
    background-color: transparent !important;
    box-shadow: none !important;
}

.st-key-right_panel [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 0.15rem !important; }
.st-key-right_panel [data-testid="stHorizontalBlock"] [data-testid="stColumn"]:not(:first-child) button {
    padding-left: 0; padding-right: 0; min-width: 0;
}

.st-key-theme_switch,
[data-testid="stLayoutWrapper"]:has(> .st-key-theme_switch) {
    position: fixed;
    top: 0.85rem;
    right: 11.5rem;
    width: auto !important;
    z-index: 1000002;
}
@media (max-width: 640px) {
    .st-key-theme_switch,
    [data-testid="stLayoutWrapper"]:has(> .st-key-theme_switch) { right: 6rem; }
}
</style>
"""

DARK_CSS = """
<style>
:root {
    color-scheme: dark;
    --hk-bg: #111713;
    --hk-panel: #19211c;
    --hk-input: #1f2923;
    --hk-border: #2f3d34;
    --hk-text: #e6eee8;
    --hk-muted: #9fb0a5;
    --hk-primary: #389860;
    --hk-primary-hover: #2d7d4e;
    --hk-primary-text: #ffffff;
    --hk-question-bg: #1d3024;
    --hk-question-border: #385b44;
    --hk-active-room-bg: #273d23;
    --hk-active-room-border: #6ea34c;
    --hk-room-border: #2e3d33;
    --hk-room-hover-bg: #1f2a23;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] {
    background-color: var(--hk-bg) !important;
    color: var(--hk-text) !important;
}
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMarkdownContainer"] p,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp li, .stApp label,
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stHeading"], .stApp [data-testid="stToolbar"] * { color: var(--hk-text) !important; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] * { color: var(--hk-muted) !important; }
.stApp [data-testid="stMarkdownContainer"] a { color: #8fd3ab !important; }
.stApp hr { border-color: var(--hk-border) !important; }

.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"],
.stApp [data-baseweb="textarea"], .stApp textarea, .stApp input {
    background-color: var(--hk-input) !important;
    color: var(--hk-text) !important;
    border-color: var(--hk-border) !important;
}
.stApp [data-baseweb="select"] svg { fill: var(--hk-text) !important; }
.stApp textarea::placeholder, .stApp input::placeholder { color: var(--hk-muted) !important; opacity: 1; }
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="menu"],
[data-baseweb="popover"] ul, [data-baseweb="popover"] li {
    background-color: var(--hk-panel) !important;
    color: var(--hk-text) !important;
}
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] {
    background-color: var(--hk-input) !important;
}

.stApp button [data-testid="stMarkdownContainer"], .stApp button [data-testid="stMarkdownContainer"] p { color: inherit !important; }
.stApp [data-testid="stBaseButton-secondary"], .stApp [data-testid="stBaseButton-secondaryFormSubmit"] {
    background-color: var(--hk-panel) !important;
    color: var(--hk-text) !important;
    border-color: var(--hk-border) !important;
}
.stApp [data-testid="stBaseButton-tertiary"] { color: var(--hk-text) !important; }
.stApp [data-testid="stBaseButton-secondary"]:hover, .stApp [data-testid="stBaseButton-tertiary"]:hover,
.stApp [data-testid="stBaseButton-secondaryFormSubmit"]:hover { background-color: var(--hk-input) !important; }

.stApp [data-testid="stForm"] { border-color: var(--hk-border) !important; }
.stApp [data-testid="stExpander"] { border-color: var(--hk-border) !important; background-color: var(--hk-panel) !important; }
.stApp [data-testid="stExpander"] summary, .stApp [data-testid="stExpander"] summary * { color: var(--hk-text) !important; }
.stApp [data-testid="stChatMessage"] { background-color: var(--hk-panel) !important; }
.stApp [class*="st-key-user_msg_wrap_"] [data-testid="stChatMessage"],
.stApp [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: var(--hk-question-bg) !important;
    border: 1px solid var(--hk-question-border) !important;
}
.stApp [data-testid="stAlert"] { background-color: rgba(120, 170, 140, 0.14) !important; }
.stApp [data-testid="stAlert"] * { color: var(--hk-text) !important; }
* { scrollbar-color: #3a4b40 transparent; }
</style>
"""


def theme_css(dark: bool) -> str:
    if dark:
        return LAYOUT_CSS + DARK_CSS
    light_bg = config_color("theme.backgroundColor") or "Canvas"
    return LAYOUT_CSS + f"<style>:root {{ --hk-bg: {light_bg}; }}</style>"


def render_streamlit_app() -> None:
    if "active_conversation_id" not in st.session_state:
        initial = valid_conversation_id(st.query_params.get("conversation", ""))
        st.session_state["active_conversation_id"] = initial
        st.query_params["conversation"] = initial
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = str(st.query_params.get("theme", "light")) == "dark"
    if "scroll_to_bottom" not in st.session_state:
        st.session_state["scroll_to_bottom"] = True

    st.markdown(theme_css(bool(st.session_state["dark_mode"])), unsafe_allow_html=True)
    with st.container(key="theme_switch"):
        st.toggle("🌙 다크 모드", key="dark_mode", on_change=sync_theme_param)

    try:
        graph, plants_df, _ = init_housekeeper_resources()
    except Exception as exc:
        st.title("🌿 우리집 식물집사")
        st.error(f"앱 초기화에 실패했습니다: {type(exc).__name__} - {exc}")
        st.caption("DB를 처음 만들거나 새 CSV로 갱신하려면 project_t 폴더에서 `python scripts/build_vector_db.py --rebuild`를 실행하세요.")
        return

    conversation_id = st.session_state["active_conversation_id"]
    history = history_store.load_history(conversation_id)
    submitted_question = None
    should_ask_plant = False

    left_col, main_col, right_col = st.columns([1.15, 3.65, 1.3], gap="medium", vertical_alignment="top")
    with left_col:
        with st.container(key="left_panel"):
            with st.container(key="cond_title"):
                st.subheader("반려식물 맞춤 조건", icon=":material/tune:")
            pet = st.selectbox("반려동물 동거 여부", ["없음", "강아지", "고양이", "강아지와 고양이"], key="pet_filter")
            light = st.selectbox("키울 장소의 채광", ["반양지", "밝은 간접광", "낮은 광량", "직사광"], key="light_filter")
            care = st.selectbox("관리 경험", ["초보자", "보통", "경험자"], key="care_filter")
            if st.button("식물 추천 받기", type="primary", width="stretch"):
                pet_phrase = "반려동물은 키우지 않고" if pet == "없음" else f"{pet}와 함께 살고"
                submitted_question = (
                    f"{pet_phrase} {light} 환경에서 {care}가 키우기 좋은 실내 반려식물을 추천해줘. "
                    "자료에 나온 근거와 반려동물 안전성도 알려줘."
                )
            st.divider()
            st.subheader("자주 묻는 질문", icon=":material/lightbulb:")
            st.caption("병해충·증상 진단")
            for index, (label, question) in enumerate(FAQ_ITEMS[:4]):
                if st.button(label, key=f"faq_{index}", width="stretch"):
                    active_plant = current_plant(history, plants_df)
                    if active_plant:
                        submitted_question = f"{active_plant}의 {question}"
                    else:
                        submitted_question = question
                        should_ask_plant = True
            st.caption("기본 관리 방법")
            for index, (label, question) in enumerate(FAQ_ITEMS[4:], start=4):
                if st.button(label, key=f"faq_{index}", width="stretch"):
                    active_plant = current_plant(history, plants_df)
                    if active_plant:
                        submitted_question = f"{active_plant}의 {question}"
                    else:
                        submitted_question = question
                        should_ask_plant = True
            st.info("내부 자료를 먼저 검색하고, 근거가 부족하면 외부 웹 자료를 추가로 확인합니다.", icon=":material/info:")

    with main_col:
        with st.container(key="main_panel"):
            render_hero()
            chat_area = st.container(key="chat_area")
            with st.container(key="input_dock"):
                status_area = st.container(key="status_area")
                with st.form("question_form", border=True, clear_on_submit=True):
                    question_input = st.text_area(
                        "질문 입력",
                        placeholder="예: 접란 잎 끝이 갈색으로 변했어. 원인이 뭘까?",
                        height=68,
                        label_visibility="collapsed",
                    )
                    send_question = st.form_submit_button("질문", type="primary", icon=":material/send:")
                bind_enter_to_submit()
                if send_question and question_input.strip():
                    submitted_question = question_input.strip()
                    should_ask_plant = False
                elif send_question:
                    st.warning("식물 이름이나 증상, 궁금한 내용을 입력해 주세요.")

            with chat_area:
                if not history and not submitted_question:
                    st.caption("무엇을 도와드릴까요? 질문을 입력하거나 아래 빠른 질문·왼쪽 조건 버튼을 눌러보세요.", text_alignment="center")

                if submitted_question:
                    with status_area:
                        if should_ask_plant:
                            store_faq_without_plant(conversation_id, submitted_question)
                        else:
                            process_question(conversation_id, submitted_question, graph)
                    st.session_state["scroll_to_bottom"] = True
                    st.rerun()

                current_history = history_store.load_history(conversation_id)
                if current_history:
                    render_turns(current_history)
                    if st.session_state.pop("scroll_to_bottom", False):
                        with st.container(key="scroll_anchor"):
                            scroll_to_bottom()
                else:
                    st.session_state.pop("scroll_to_bottom", None)

    with right_col:
        with st.container(key="right_panel"):
            st.subheader("대화 이력", icon=":material/history:")
            st.button("새 대화", icon=":material/edit_square:", width="stretch", on_click=start_new_conversation)
            meta = load_chat_meta()
            conversations = history_store.list_conversations(limit=30)
            if not conversations:
                st.caption("아직 대화 이력이 없습니다.")
            else:
                for item in conversations:
                    render_conversation_item(item, conversation_id, plants_df, meta["titles"])
            st.caption("식물명이 자주 언급되면 대화 제목에도 반영됩니다.")


if __name__ == "__main__":
    render_streamlit_app()