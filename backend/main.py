"""FastAPI API for Olikappa Travels: booking enquiries and RAG-grounded chat."""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment,misc]

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
client = OpenAI(api_key=OPENAI_KEY) if OPENAI_KEY and OpenAI else None

GUIDE = [
    {"id":"kerala","title":"Kerala journey","text":"Kerala is a six-day slow travel journey through palm-lined backwaters, hill country, and the coast. Sample price starts at ₹28,500 per person. The experience can include a houseboat, local food, and time to slow down."},
    {"id":"rajasthan","title":"Rajasthan journey","text":"The seven-day Rajasthan journey brings together Jaipur’s colourful lanes, a heritage haveli stay, and a sunset in the desert. Sample price starts at ₹36,000 per person."},
    {"id":"bali","title":"Bali journey","text":"Bali beyond the beach is an eight-day journey with temple visits, green valley walks, and time to slow down. Sample price starts at ₹54,000 per person."},
    {"id":"kyoto","title":"Kyoto guide","text":"Kyoto is known for quiet temple paths, traditional neighbourhoods, gardens, and seasonal beauty. Share your dates to start planning."},
    {"id":"booking","title":"Enquiries and pricing","text":"Displayed journey prices are sample per-person starting prices, not a live quote. Final pricing, availability, accommodation, transport, and inclusions must be confirmed by the Olikappa travel team based on dates and preferences. Enquiries do not take payment."},
    {"id":"contact","title":"Contact","text":"The Olikappa travel team is available Monday to Saturday, 9am–6pm India Standard Time, at hello@olikappatravels.com or +91 98765 43210."},
    {"id":"recommendations","title":"Choosing a journey","text":"Choose Kerala for backwaters, food, and an easy pace; Rajasthan for forts, heritage, and desert colour; Bali for island scenery and temple culture. The team can tailor a journey for family, adventure, or slow travel."},
]
TOKEN_RE = re.compile(r"[\w₹]+", re.UNICODE)
app = FastAPI(title="Olikappa Travels API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","), allow_methods=["GET", "POST"], allow_headers=["*"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1200)


class BookingRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: EmailStr
    destination: str = Field(min_length=1, max_length=160)
    date: str = Field(default="", max_length=20)
    travelers: str = Field(default="", max_length=40)
    budget: str = Field(default="", max_length=60)
    notes: str = Field(default="", max_length=1500)


def keyword_retrieve(question: str, limit: int = 3) -> list[dict[str, str]]:
    query = set(TOKEN_RE.findall(question.lower()))
    scored = []
    for item in GUIDE:
        words = TOKEN_RE.findall((item["title"] + " " + item["text"]).lower())
        score = sum(1 for word in words if word in query)
        if score:
            scored.append((score, item))
    return [item for _, item in sorted(scored, key=lambda pair: pair[0], reverse=True)[:limit]]


def retrieve(question: str) -> tuple[list[dict[str, str]], str]:
    if client:
        try:
            query_vector = client.embeddings.create(model="text-embedding-3-small", input=question).data[0].embedding
            vectors: dict[str, list[float]] = app.state.vectors
            ranked = []
            for item in GUIDE:
                if item["id"] not in vectors:
                    vectors[item["id"]] = client.embeddings.create(model="text-embedding-3-small", input=item["text"]).data[0].embedding
                a, b = query_vector, vectors[item["id"]]
                dot = sum(x * y for x, y in zip(a, b))
                norm_a = sum(x * x for x in a) ** .5
                norm_b = sum(y * y for y in b) ** .5
                ranked.append((dot / (norm_a * norm_b or 1), item))
            ranked.sort(key=lambda pair: pair[0], reverse=True)
            return [item for _, item in ranked[:3]], "llm-rag"
        except Exception:
            # Keep the assistant useful if the embeddings endpoint is temporarily down.
            pass
    return keyword_retrieve(question), "rag"


@app.on_event("startup")
def initialize_vectors() -> None:
    app.state.vectors = {}


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "llm_configured": bool(client), "model": MODEL if client else None, "retrieval": "embeddings with keyword fallback" if client else "keyword"}


@app.post("/api/chat")
def chat(payload: ChatRequest) -> dict[str, Any]:
    sources, mode = retrieve(payload.message.strip())
    context = "\n\n".join(f"[{item['title']}] {item['text']}" for item in sources)
    if not client:
        answer = context or "I can help with Kerala, Rajasthan, Bali, Kyoto, sample trip prices, and planning enquiries. What kind of trip do you have in mind?"
    else:
        try:
            result = client.chat.completions.create(model=MODEL, temperature=0.3, messages=[
                {"role":"system","content":"You are Oli, the Olikappa Travels assistant. Answer warmly and briefly. Use only the supplied Olikappa guide for business facts. Never invent live availability, bookings, inclusions, or final prices. Explain when prices are samples and direct booking requests to an enquiry. If the context lacks an answer, say so and offer hello@olikappatravels.com."},
                {"role":"user","content":f"Olikappa guide context:\n{context}\n\nTraveler question: {payload.message}"},
            ])
            answer = result.choices[0].message.content or "I couldn’t prepare an answer just now. Please try again."
        except Exception as exc:
            raise HTTPException(status_code=502, detail="The assistant is temporarily unavailable") from exc
    return {"answer": answer, "sources": [item["title"] for item in sources], "mode": mode}


@app.post("/api/bookings", status_code=201)
def create_booking(payload: BookingRequest) -> dict[str, Any]:
    record = {"id": str(uuid.uuid4()), "created_at": datetime.now(timezone.utc).isoformat(), **payload.model_dump(), "status": "new"}
    try:
        with (DATA_DIR / "enquiries.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Could not save your enquiry") from exc
    return {"ok": True, "id": record["id"]}
