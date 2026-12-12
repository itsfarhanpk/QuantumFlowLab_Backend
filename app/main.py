import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes.api import router

app = FastAPI(title="QuantumFlow Lab API", version="0.1.0",
              description="Scientific API for quantum transport research prototyping")
origin_setting = os.getenv("CORS_ORIGINS", "*").strip()
origins = ["*"] if origin_setting == "*" else [
    origin.strip() for origin in origin_setting.split(",") if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)
app.include_router(router, prefix="/api")
