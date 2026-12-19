from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch
from model import TinyGPT

app = FastAPI(title="HemalathaGPT API")

ckpt = torch.load("HemalathaGPT.pt", map_location="cpu")
cfg = ckpt["config"]
stoi, itos = ckpt["stoi"], ckpt["itos"]

model = TinyGPT(**cfg)
model.load_state_dict(ckpt["model"])
model.eval()

encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: "".join(itos[i] for i in l)


@torch.no_grad()
def generate(q, max_new=150, temperature=0.2):
    prompt = f"Q: {q.lower().strip(' ?!.')}\nA:"
    idx = torch.tensor([encode(prompt)])
    for _ in range(max_new):
        logits, _ = model(idx[:, -cfg["block_size"]:])
        probs = torch.softmax(logits[:, -1, :] / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt], dim=1)
        if itos[nxt.item()] == "\n":
            break
    return decode(idx[0].tolist())[len(prompt):].strip()


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/chat")
def chat(req: ChatRequest):
    return {"answer": generate(req.question)}