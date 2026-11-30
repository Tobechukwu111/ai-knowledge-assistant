from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.database import get_db
from app.models.knowledge import Conversation
from app.schemas.knowledge import ChatRequest, ChatResponse, ConversationOut
from app.services.agent import run_assistant_turn

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(db: Session = Depends(get_db)):
    return list(
        db.scalars(select(Conversation).options(joinedload(Conversation.messages)).order_by(Conversation.id.desc()))
        .unique()
        .all()
    )


@router.get("/conversations/{conversation_id}", response_model=ConversationOut)
def get_conversation(conversation_id: int, db: Session = Depends(get_db)):
    conv = db.scalar(
        select(Conversation).options(joinedload(Conversation.messages)).where(Conversation.id == conversation_id)
    )
    if not conv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    return conv


@router.post("/", response_model=ChatResponse)
def chat_query(payload: ChatRequest, db: Session = Depends(get_db)):
    return run_assistant_turn(db, payload)
