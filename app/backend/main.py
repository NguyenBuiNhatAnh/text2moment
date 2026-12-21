from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.videos import router as videos_router
from api.localization import router as localization_router
from core.minio import ensure_bucket
from services.clip_localizer import ClipLocalizer


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_bucket()

    # Load CLIP once; reuse it for subsequent localization requests.
    app.state.clip_localizer = ClipLocalizer()

    yield


app = FastAPI(
    title="Text2Moment API",
    description="Zero-shot Text-to-Video Moment Retrieval",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(videos_router)
app.include_router(localization_router)


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "text2moment"}
