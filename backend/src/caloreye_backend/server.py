import asyncio
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import UnidentifiedImageError

from caloreye_backend.pipeline import (
    CLASSIFIER_VERSION,
    SEGMENTER_VERSION,
    build_default_pipeline,
)

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
STATUS_OK = "ok"
STATUS_LOADING = "loading"
HTTP_BAD_REQUEST = 400
HTTP_SERVICE_UNAVAILABLE = 503
IMAGE_FILE_PARAM = File(...)

class AppState:
    def __init__(self, pipeline_factory: Callable) -> None:
        self.pipeline_factory = pipeline_factory
        self.pipeline = None
        self.executor = ThreadPoolExecutor(max_workers=1)

    def load(self) -> None:
        if self.pipeline is None:
            self.pipeline = self.pipeline_factory()

    def close(self) -> None:
        self.executor.shutdown(wait=False)

def create_app(
        pipeline_factory: Callable = build_default_pipeline,
        *,
        load_on_startup: bool = True
) -> FastAPI:
    state = AppState(pipeline_factory)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if load_on_startup:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(state.executor, state.load)

        yield
        state.close()

    app = FastAPI(title="CalorEye Demo Backend", version="0.1.0", lifespan=lifespan)
    app.state.demo = state

    @app.get("/health")
    async def health() -> JSONResponse:
        if state.pipeline is None:
            return JSONResponse(
                status_code=HTTP_SERVICE_UNAVAILABLE,
                content={"status": STATUS_LOADING}
            )

        return JSONResponse(
            status_code=200,
            content={
                "status": STATUS_OK,
                "model_versions": {
                    "segmenter": SEGMENTER_VERSION,
                    "classifier": CLASSIFIER_VERSION
                }
            }
        )

    @app.post("/analyze")
    async def analyze_image(
            image: UploadFile = IMAGE_FILE_PARAM,
            include_mask: bool = True
    ) -> dict:
        if state.pipeline is None:
            raise HTTPException(
                status_code=HTTP_SERVICE_UNAVAILABLE,
                detail="models are loading"
            )

        raw_bytes = await image.read()

        if not raw_bytes:
            raise HTTPException(status_code=HTTP_BAD_REQUEST, detail="empty image upload")

        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=HTTP_BAD_REQUEST,
                detail=f"image exceeds {MAX_UPLOAD_BYTES} bytes"
            )

        loop = asyncio.get_running_loop()

        try:
            result = await loop.run_in_executor(
                state.executor,
                lambda: state.pipeline.analyze(raw_bytes, include_mask=include_mask)
            )
        except (UnidentifiedImageError, OSError, ValueError) as error:
            raise HTTPException(
                status_code=HTTP_BAD_REQUEST,
                detail=f"unreadable image: {error}"
            ) from error

        logger.info(
            "analyzed image bytes=%d items=%d kcal=%s total_ms=%s",
            len(raw_bytes),
            len(result.items),
            result.total.get("kcal"),
            result.timing_ms.get("total")
        )

        return result.to_dict()

    return app
