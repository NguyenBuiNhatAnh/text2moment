
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.backend.database import Base, engine
from app.backend import models
from app.backend.api.videos import router as videos_router
from app.backend.services.storage import initialize_storage

app = FastAPI(
    title="Text2Moment API",
    description="Video Retrieval and Temporal Localization",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)
    initialize_storage()


app.include_router(videos_router)


@app.get("/")
def root():
    return {
        "message": "Text2Moment API is running",
        "status": "ok",
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "service": "text2moment-backend",
    }
