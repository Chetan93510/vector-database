# === File: app/search.py ===
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List
import numpy as np
from app.embedder import model
from app.vector_handler import load_index

router = APIRouter()
index, metadata = load_index()

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    tags: str = ""
    region: str = ""
    framework: str = ""

class SearchResult(BaseModel):
    source: str
    url: str
    score: float
    tags: str = ""
    region: str = ""
    framework: str = ""

@router.post("/search", response_model=List[SearchResult])
def search_vectors(req: QueryRequest):
    if index is None or not metadata:
        raise HTTPException(status_code=503, detail="Index not ready")
    emb = model.encode([req.query])
    distances, indices = index.search(np.array(emb).astype("float32"), req.top_k)
    
    results = []
    for score, idx in zip(distances[0], indices[0]):
        if idx >= len(metadata): continue
        meta = metadata[idx]
        if req.tags and req.tags.lower() not in meta.get("tags", "").lower():
            continue
        if req.region and req.region.lower() not in meta.get("region", "").lower():
            continue
        if req.framework and req.framework.lower() not in meta.get("framework", "").lower():
            continue
        results.append(SearchResult(**meta, score=float(score)))
    return results
