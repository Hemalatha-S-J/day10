import streamlit as st
import torch
from model import TinyGPT

st.set_page_config(page_title="HemalathaGPT", page_icon="🤖")
st.title("🤖 HemalathaGPT")
st.caption("Hemalatha's personal language model, trained from scratch")

@st.cache_resource
def load_model():
    ckpt = torch.load("HemalathaGPT.pt", map_location="cpu")
    cfg = ckpt["config"]
    model = TinyGPT(**cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt["stoi"], ckpt["itos"]

model, cfg, stoi, itos = load_model()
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

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

if q := st.chat_input("Ask me something..."):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)
    a = chat(q)
    st.session_state.messages.append({"role": "assistant", "content": a})
    with st.chat_message("assistant"):
        st.write(a)