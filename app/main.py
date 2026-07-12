"""AI Customer Support Agent — RAG + ticket handoff."""

import uuid

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.rag.index import SimpleRAGIndex, chunk_text

app = FastAPI(title="SupportAgent API", version="1.0.0", description="RAG customer support with human handoff.")

KB = SimpleRAGIndex()

DEFAULT_KB = """
Shipping: Free shipping on orders over €400 in the EU. Standard delivery 2-5 business days.
Returns: 14-day return window. Items must be unused. Customer pays return shipping unless defective.
Warranty: Performance parts carry 12-month manufacturer warranty. Installation errors not covered.
Payments: We accept card, PayPal, and bank transfer. Invoices sent by email within 24 hours.
API access: Enterprise clients receive API keys from account manager. Rate limit 120 req/min.
"""

for i, chunk in enumerate(chunk_text(DEFAULT_KB)):
    KB.add(f"kb_{i}", chunk, {"source": "policy_v3"})
KB.build()


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=2, max_length=2000)
    session_id: str | None = None


class IngestRequest(BaseModel):
    document_id: str
    text: str = Field(..., min_length=20)


def auth(x_api_key: str = Header(...)) -> None:
    if x_api_key != settings.api_key:
        raise HTTPException(401, "Invalid API key")


async def generate_reply(message: str, context: str) -> tuple[str, bool]:
    """Returns (reply, needs_human)."""
    lower = message.lower()
    if any(w in lower for w in ["lawyer", "legal action", "chargeback dispute", "fraud report"]):
        return ("Escalating to a specialist — you'll hear back within 4 business hours.", True)

    if settings.openai_api_key:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=settings.openai_api_key)
        prompt = f"""You are a helpful support agent. Use ONLY the context below.
If unsure, say you will connect the user to a human agent.

Context:
{context}

Customer: {message}
"""
        r = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        text = r.choices[0].message.content or ""
        needs_human = "human agent" in text.lower() or "specialist" in text.lower()
        return text.strip(), needs_human

    # Offline fallback
    if "return" in lower:
        return ("You can return within 14 days if the item is unused. Need your order ID to start a return.", False)
    if "ship" in lower or "delivery" in lower:
        return ("EU orders over €400 ship free. Delivery usually takes 2-5 business days.", False)
    return (
        "I found related policy info but want a human to confirm details. Connecting you to support.",
        True,
    )


@app.get("/health")
def health():
    return {"status": "ok", "service": "support-agent", "kb_chunks": len(KB.chunks)}


@app.post("/v1/kb/ingest", dependencies=[Depends(auth)])
def ingest(body: IngestRequest):
    for i, chunk in enumerate(chunk_text(body.text)):
        KB.add(f"{body.document_id}_{i}", chunk, {"source": body.document_id})
    KB.build()
    return {"ingested_chunks": len(chunk_text(body.text)), "total_chunks": len(KB.chunks)}


@app.post("/v1/chat")
async def chat(body: ChatRequest):
    session = body.session_id or str(uuid.uuid4())
    hits = KB.search(body.message, top_k=3)
    context = "\n---\n".join(c.text for c, _ in hits) or "No policy context found."
    reply, handoff = await generate_reply(body.message, context)
    return {
        "session_id": session,
        "reply": reply,
        "handoff_to_human": handoff,
        "sources": [{"id": c.id, "score": round(s, 3)} for c, s in hits],
    }
