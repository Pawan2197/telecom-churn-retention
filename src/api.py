from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(title="Support Ticket Triage API")

MODEL_PATH = "distilbert-base-uncased"  # Replace with 'saved_model' after running train.py
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, num_labels=8)
model.eval()

QUEUES = [
    "Billing & Refunds", "Technical Outage", "Account Access", "API Integration",
    "Feature Request", "Performance & Latency", "Security & Compliance", "General Inquiry"
]


class TicketRequest(BaseModel):
    text: str


@app.post("/predict")
def predict_queue(req: TicketRequest):
    inputs = tokenizer(req.text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    idx = int(torch.argmax(probs).item())
    return {
        "predicted_queue": QUEUES[idx],
        "confidence": round(float(probs[idx].item()), 4)
    }
