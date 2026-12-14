from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from backend.config import settings
from backend.database.db_models import Base 

# SQLite needs this option when the same connection is used by FastAPI worker
# threads. Other database engines do not accept the argument.
connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
db_engine = create_engine(
    settings.DATABASE_URL,
    echo=False,
    future=True,
    connect_args=connect_args,
)

# 创建所有表
Base.metadata.create_all(bind=db_engine)

#create session
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=db_engine)


#create session, session to fastAPI, then close session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
