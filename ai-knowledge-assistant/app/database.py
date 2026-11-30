from collections.abc import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings

engine = create_engine(settings.database_url, pool_pre_ping=True, pool_recycle=3600)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def has_pgvector() -> bool:
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            ).first()
            if row:
                return True
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
            return True
    except Exception:
        return False


def init_db() -> None:
    from app.models import knowledge  # noqa: F401

    Base.metadata.create_all(bind=engine)
    if has_pgvector():
        try:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        f"ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS embedding_vec vector({settings.embedding_dim})"
                    )
                )
        except Exception:
            pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
