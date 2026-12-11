import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger("plant_housekeeper.history")


class UserHistoryStore:
    """user_id 별로 이전 대화 턴(user / assistant)을 JSON 파일에 저장하고 조회합니다."""

    def __init__(self, history_dir: str = "./user_chat_histories", max_turns: int = 20):
        self.history_dir = history_dir
        self.max_turns = max(1, int(max_turns))
        try:
            os.makedirs(self.history_dir, exist_ok=True)
        except OSError as exc:
            logger.error("대화 이력 디렉터리 생성 실패(%s): %s", self.history_dir, exc)

    def _user_file(self, user_id: str) -> str:
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(user_id).strip() or "default_user")
        return os.path.join(self.history_dir, f"{safe_id}.json")

    def load_history(self, user_id: str) -> List[Dict[str, str]]:
        path = self._user_file(user_id)
        if not os.path.exists(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                logger.warning("대화 이력 형식이 올바르지 않아 초기화합니다: %s", path)
                return []
            history = []
            for item in data:
                if not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}:
                    continue
                message = {"role": str(item["role"]), "content": str(item.get("content", ""))}
                if item["role"] == "assistant":
                    for key in ("sources", "images"):
                        value = item.get(key)
                        if isinstance(value, list):
                            message[key] = value
                history.append(message)
            return history
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("대화 이력 로드 실패(%s): %s", path, exc)
            return []
        except Exception as exc:
            logger.exception("예상치 못한 대화 이력 로드 오류(%s): %s", path, exc)
            return []

    def append_turn(
        self,
        user_id: str,
        user_msg: str,
        assistant_msg: str,
        *,
        assistant_sources: Optional[List[Dict[str, str]]] = None,
        assistant_images: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, Any]]:
        history = self.load_history(user_id)
        history.append({"role": "user", "content": str(user_msg)})
        response: Dict[str, Any] = {"role": "assistant", "content": str(assistant_msg)}
        if assistant_sources:
            response["sources"] = assistant_sources
        if assistant_images:
            response["images"] = assistant_images
        history.append(response)
        trimmed = history[-(self.max_turns * 2):]
        path = self._user_file(user_id)
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(trimmed, f, ensure_ascii=False, indent=2)
        except OSError as exc:
            logger.error("대화 이력 저장 실패(%s): %s", path, exc)
        except Exception as exc:
            logger.exception("예상치 못한 대화 이력 저장 오류(%s): %s", path, exc)
        return trimmed

    def clear_history(self, user_id: str) -> None:
        path = self._user_file(user_id)
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError as exc:
            logger.warning("대화 이력 삭제 실패(%s): %s", path, exc)

    def list_conversations(self, limit: int = 30) -> List[Dict[str, Any]]:
        conversations = []
        try:
            for filename in os.listdir(self.history_dir):
                if not filename.endswith(".json"):
                    continue
                user_id = filename[:-5]
                path = os.path.join(self.history_dir, filename)
                history = self.load_history(user_id)
                first_question = next(
                    (m["content"].strip() for m in history if m.get("role") == "user"),
                    "새 대화",
                )
                conversations.append({
                    "user_id": user_id,
                    "first_question": first_question,
                    "updated_at": os.path.getmtime(path),
                })
        except OSError as exc:
            logger.warning("대화 목록을 읽지 못했습니다: %s", exc)
        conversations.sort(key=lambda item: item["updated_at"], reverse=True)
        return conversations[:max(0, limit)]


def format_history_for_prompt(history: Optional[List[Dict[str, str]]], limit: int = 6) -> str:
    if not history:
        return "이전 대화 없음"
    try:
        recent = history[-limit:]
        lines = []
        for item in recent:
            if not isinstance(item, dict):
                continue
            role = "사용자" if item.get("role") == "user" else "식물집사"
            content = str(item.get("content", "")).strip()
            if content:
                lines.append(f"- {role}: {content[:250]}")
        return "\n".join(lines) if lines else "이전 대화 없음"
    except Exception as exc:
        logger.warning("대화 이력 포맷팅 오류: %s", exc)
        return "이전 대화 없음"
