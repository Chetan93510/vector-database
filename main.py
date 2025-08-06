from typing import Union
from fastapi import FastAPI
from app.scraper import scrape_all_sites
from app.search import search_vectors
from app.vector_handler import load_index
from contextlib import asynccontextmanager

global_index = None
global_metadata = []

@asynccontextmanager
async def lifespan(app: FastAPI):
    global global_index, global_metadata
    global_index, global_metadata = scrape_all_sites()
    yield

app = FastAPI(title="ESG Scraper", lifespan=lifespan)

# Include `/search` route from `search.py`
from app.search import router as search_router
app.include_router(search_router)
