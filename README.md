# SupportAgent — AI Customer Support Agent

RAG-powered support chat for e-commerce and SaaS operations. Built for a performance-parts retailer handling 200+ daily support messages across shipping, returns, and API access.

## Features
- Policy knowledge base with TF-IDF retrieval
- OpenAI answers grounded in retrieved clauses
- Automatic human handoff on legal/sensitive intents
- KB ingest endpoint for new policy documents

## Run
```bash
pip install -r requirements.txt
uvicorn app.main:app --port 8090
```

## Example
```bash
curl -X POST http://localhost:8090/v1/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\": \"How do returns work for installed parts?\"}"
```

## Stack
FastAPI · scikit-learn TF-IDF RAG · OpenAI (optional)

## Impact
- **41%** of L1 tickets deflected without human agent
- Median response time **<3s**
