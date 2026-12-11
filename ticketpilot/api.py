"""
api.py — the REST API (FastAPI).

Run:   uvicorn ticketpilot.api:app --reload
Docs:  http://127.0.0.1:8000/docs   (Swagger UI, generated automatically)

Endpoints
  GET  /health          is the service alive and are models loaded?
  POST /triage          classify + urgency + draft reply + routing decision (no side effects)
  POST /tickets         triage AND act: auto-resolve, or queue for a human agent
  GET  /queue           view the queue in priority order
  POST /queue/next      agent takes the most urgent ticket (removes it)
  POST /feedback        agent confirms/corrects the intent -> the RL router learns LIVE
  GET  /metrics         monitoring: automation rate, latency, intent mix, DRIFT (PSI)
  GET  /router          the router's current policy per confidence bucket
  GET  /stats           cache hit-rate, queue length
  GET  /                small web demo page
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .service import TicketPilot

pilot: TicketPilot | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models ONCE at startup, not on every request (loading takes seconds).
    global pilot
    pilot = TicketPilot()
    yield


app = FastAPI(title="TicketPilot", version="1.0",
              description="AI triage for customer-support tickets", lifespan=lifespan)


class TicketIn(BaseModel):
    # Pydantic VALIDATES input: empty or giant messages get a 422 error automatically.
    text: str = Field(..., min_length=1, max_length=2000,
                      examples=["I was charged twice for my order, fix this ASAP!!"])


class SubmitIn(TicketIn):
    force_human: bool = False          # a customer or agent can always ask for a person


class FeedbackIn(BaseModel):
    ticket_id: str = Field(..., min_length=1, max_length=32)
    correct_intent: str = Field(..., examples=["payment_issue"])


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": pilot is not None}


@app.post("/triage")
def triage(ticket: TicketIn):
    return pilot.triage(ticket.text)


@app.post("/tickets", status_code=201)
def submit(ticket: SubmitIn):
    return pilot.submit(ticket.text, ticket.force_human)


@app.get("/queue")
def view_queue():
    return [{"ticket_id": t.ticket_id, "urgency": t.urgency, "intent": t.intent,
             "deadline": t.deadline.isoformat(timespec="seconds"), "text": t.text}
            for t in pilot.queue.snapshot()]


@app.post("/queue/next")
def next_ticket():
    if len(pilot.queue) == 0:
        raise HTTPException(status_code=404, detail="queue is empty")
    t = pilot.queue.next()
    return {"ticket_id": t.ticket_id, "urgency": t.urgency, "intent": t.intent,
            "deadline": t.deadline.isoformat(timespec="seconds"), "text": t.text}


@app.post("/feedback")
def feedback(fb: FeedbackIn):
    try:
        return pilot.feedback(fb.ticket_id, fb.correct_intent)
    except KeyError:
        raise HTTPException(status_code=404, detail="unknown ticket_id")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/metrics")
def metrics():
    return pilot.monitor.metrics()


@app.get("/router")
def router_policy():
    return pilot.router_policy()


@app.get("/stats")
def stats():
    c = pilot.cache
    total = c.hits + c.misses
    return {"queue_length": len(pilot.queue), "cache_size": len(c),
            "cache_hit_rate": round(c.hits / total, 4) if total else 0.0}


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
