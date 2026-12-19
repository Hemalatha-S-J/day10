import torch
from model import TinyGPT

ckpt = torch.load("HemalathaGPT.pt", map_location="cpu")
cfg = ckpt["config"]
stoi, itos = ckpt["stoi"], ckpt["itos"]

model = TinyGPT(**cfg)
model.load_state_dict(ckpt["model"])
model.eval()

encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: "".join(itos[i] for i in l)

@torch.no_grad()
def chat(q, max_new=150, temperature=0.2):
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

print("Ready. Mudikka exit type pannu.")
while True:
    q = input("You: ")
    if q == "exit":
        break
    print(chat(q))