import logging
import os
import re
from typing import Optional

from dotenv import load_dotenv

logger = logging.getLogger("plant_housekeeper")


def load_env_from_path(env_path: str = ".env", override: bool = True) -> str:
    """환경변수(.env) 파일을 로드하고 필수 API 키 존재 여부를 검증합니다."""
    resolved_path = os.path.abspath(env_path)
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f".env 파일을 찾을 수 없습니다: {resolved_path}")

    loaded = load_dotenv(dotenv_path=resolved_path, override=override)
    if not loaded:
        logger.warning(".env 파일을 읽었으나 새로 로드된 항목이 없거나 비어 있습니다: %s", resolved_path)

    required_keys = ["OPENAI_API_KEY", "TAVILY_API_KEY"]
    missing = [k for k in required_keys if not os.getenv(k, "").strip()]
    if missing:
        raise EnvironmentError(
            f"{resolved_path} 파일에 다음 필수 키가 비어 있거나 없습니다: {', '.join(missing)}"
        )
    return resolved_path


def make_thread_id(user_id: str, reset_seq: int = 0) -> str:
    """이력 초기화 시 LangGraph 체크포인트 상태가 꼬이지 않도록 세션 토큰을 결합합니다."""
    clean_uid = re.sub(r"[^a-zA-Z0-9_-]", "_", str(user_id).strip() or "default_user")
    return f"{clean_uid}::reset_{max(0, int(reset_seq))}"


def is_valid_url(url: Optional[str]) -> bool:
    """http/https 형식의 유효한 URL 문자열인지 검사합니다."""
    u = str(url or "").strip()
    return bool(re.match(r"^https?://\S+", u))


def is_likely_image_url(url: Optional[str]) -> bool:
    """확장자 또는 키워드 기반으로 식물 이미지 URL 가능성을 판별합니다."""
    if not is_valid_url(url):
        return False
    u = str(url).strip()
    lower = u.lower().split("?")[0]
    img_exts = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")
    return lower.endswith(img_exts) or any(
        k in u.lower() for k in ["image", "img", "photo", "plant", "grovia"]
    )
