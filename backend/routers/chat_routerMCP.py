import json
import logging
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database.db_connection import get_db
from backend.database.db_models import Conversation, Message
from backend.models.chat_model import consult_llm
from backend.models.vision_model import analyze_tongue_image
from backend.services.image_service import validate_and_save_image

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)


def _get_conversation(
    db: Session,
    user_id: str,
    conversation_id: Optional[int],
) -> Conversation:
    if conversation_id is not None:
        conversation = (
            db.query(Conversation)
            .filter(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
            .first()
        )
        if conversation is None:
            raise HTTPException(status_code=404, detail="会话不存在或不属于当前用户")
        return conversation

    conversation = (
        db.query(Conversation)
        .filter(Conversation.user_id == user_id)
        .order_by(Conversation.created_at.desc(), Conversation.id.desc())
        .first()
    )
    if conversation is None:
        conversation = Conversation(user_id=user_id)
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
    return conversation


@router.post("/conversations")
def create_conversation(
    user_id: str = Form("1"),
    db: Session = Depends(get_db),
):
    conversation = Conversation(user_id=user_id)
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return {"id": conversation.id, "user_id": conversation.user_id}


@router.get("/conversations")
def list_conversations(user_id: str = "1", db: Session = Depends(get_db)):
    conversations = (
        db.query(Conversation)
        .filter(Conversation.user_id == user_id)
        .order_by(Conversation.created_at.desc(), Conversation.id.desc())
        .all()
    )
    return [
        {
            "id": item.id,
            "created_at": item.created_at,
            "message_count": len(item.messages),
        }
        for item in conversations
    ]


@router.get("/conversations/{conversation_id}/messages")
def list_messages(
    conversation_id: int,
    user_id: str = "1",
    db: Session = Depends(get_db),
):
    conversation = _get_conversation(db, user_id, conversation_id)
    return [
        {
            "id": message.id,
            "role": message.role,
            "content": message.content,
            "has_image": bool(message.image_path),
            "created_at": message.created_at,
        }
        for message in conversation.messages
    ]



@router.post("/send")
async def chat_stream(
    user_input: Optional[str] = Form(None),
    user_id: str = Form("1"),
    conversation_id: Optional[int] = Form(None),
    db: Session = Depends(get_db),
    tongue_image: Optional[UploadFile] = File(None),
):
    normalized_input = (user_input or "").strip()
    if not normalized_input and tongue_image is None:
        raise HTTPException(status_code=400, detail="请输入问题或上传舌象图片")

    conversation = _get_conversation(db, user_id, conversation_id)
    recent_messages = (
        db.query(Message)
        .filter(Message.conversation_id == conversation.id)
        .order_by(Message.id.desc())
        .limit(settings.MAX_HISTORY_MESSAGES)
        .all()
    )
    recent_messages.reverse()
    chat_history = [
        {
            "role": "user" if message.role == "user" else "assistant",
            "content": message.content
            if isinstance(message.content, str)
            else json.dumps(message.content, ensure_ascii=False),
        }
        for message in recent_messages
    ]

    tongue_feature = None
    image_path = None

    if tongue_image:
        image_path = await validate_and_save_image(tongue_image)
        try:
            tongue_feature = await analyze_tongue_image(image_path)
        except Exception as e:
            logger.warning("舌象分析失败: %s", e)
            tongue_feature = "本次舌象图片分析失败，不能根据该图片得出舌象特征。"

    prompt = normalized_input or "我上传了一张舌象照片，请结合舌象特征进行分析，并告诉我还需要补充哪些症状信息。"

    try:
        consultation = await consult_llm(
            question=prompt,
            tongue_feature=tongue_feature or "",
            chat_history=chat_history,
        )
    except Exception as e:
        logger.exception("问诊模型调用失败")
        raise HTTPException(status_code=503, detail="问诊模型暂时不可用，请稍后重试") from e

    answer = consultation["answer"]
    references = consultation["references"]

    user_message = Message(
        conversation_id=conversation.id,
        role="user",
        content=normalized_input or "[上传舌象图片]",
        image_path=image_path,
    )
    assistance_message = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=answer,
    )

    try:
        db.add_all([user_message, assistance_message])
        db.commit()
    except Exception as e:
        db.rollback()
        logger.exception("保存会话消息失败")
        raise HTTPException(status_code=500, detail="保存会话失败") from e

    return {
        "conversation_id": conversation.id,
        "user_input": normalized_input,
        "answer": answer,
        "references": references,
        "history_length": len(chat_history) + 2,
    }

