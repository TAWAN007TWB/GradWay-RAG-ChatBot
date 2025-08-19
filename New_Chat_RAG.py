# pip install openai gradio
# setx OPENAI_API_KEY ""
# python New_Chat_RAG.py
#มหาวิทยาลัยเชียงใหม่ คณะวิศวกรรมศาสตร์ สาขาวิศวกรรมคอมพิวเตอร์ รอบ 1 รับกี่คน?


import os
import glob
import pickle
import re
from typing import List, Tuple

import numpy as np
import gradio as gr
from openai import OpenAI

# =========================
# CONFIG
# =========================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("กรุณาตั้งค่า OPENAI_API_KEY เป็นตัวแปรแวดล้อมก่อนใช้งาน")

# Path to your text corpus. Structure recommended:
# C:\school\GithubRepo\GradWay\src\data\<UniversityName>\*.txt
DOCS_FOLDER = os.getenv("DOCS_FOLDER", r"C:\school\GithubRepo\GradWay\src\data")

# Cache files (created automatically after first run)
CACHE_META = os.path.join(DOCS_FOLDER, "rag_cache.pkl")
CACHE_EMB  = os.path.join(DOCS_FOLDER, "rag_emb.npy")

# Models
EMBED_MODEL   = "text-embedding-3-large"   # high quality embeddings
PREFERRED_MODELS: List[str] = [
    "gpt-5",         # best overall
    "gpt-5-mini",    # cheaper + fast
    "gpt-5-nano",    # ultra fast / lightweight
]

SYSTEM_PROMPT = (
    "คุณคือที่ปรึกษาการรับเข้าศึกษาระดับมหาวิทยาลัยที่เชี่ยวชาญโปรแกรมต่างๆ "
    "ใช้เอกสารรับเข้าที่มีให้เป็นข้อมูลพื้นฐานในการตอบคำถามนักเรียน "
    "ถ้าหาคำตอบไม่พบ ให้ตอบว่ายังไม่มีข้อมูลนั้น แต่พยายามหาข้อมูลใกล้เคียง"
)

# Regex to detect “รอบ 1 / Portfolio”
ROUND1_PAT = re.compile(r"(?:\bround\s*1\b|รอบ\s*1|แฟ้มสะสมผลงาน|portfolio)", re.I)

# =========================
# INIT CLIENT
# =========================
client = OpenAI(api_key=OPENAI_API_KEY)

# =========================
# LOAD + CHUNK + EMBEDDINGS (with cache)
# =========================
def load_or_build_index(
    docs_folder: str,
    cache_meta: str,
    cache_emb: str,
    embed_model: str
) -> Tuple[list, np.ndarray, list]:
    """
    Returns:
        docs: List[{'text': str, 'uni': str}]
        emb_matrix: np.ndarray [N, D]
        uni_names: List[str]
    """
    if os.path.exists(cache_meta) and os.path.exists(cache_emb):
        with open(cache_meta, "rb") as f:
            docs, uni_names = pickle.load(f)
        emb_matrix = np.load(cache_emb)
        print("♻️ โหลด embeddings จาก cache สำเร็จ")
        return docs, emb_matrix, uni_names

    docs = []
    pattern = os.path.join(docs_folder, "**", "*.txt")
    files = glob.glob(pattern, recursive=True)
    if not files:
        raise FileNotFoundError(
            f"❌ ไม่พบไฟล์ .txt ใต้โฟลเดอร์: {docs_folder}\n"
            f"โปรดสร้างโครงสร้าง: data/<UniversityName>/*.txt"
        )

    for path in files:
        uni = os.path.basename(os.path.dirname(path))
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()

        # simple word-based chunking
        tokens = text.split()
        window, stride = 300, 100
        for i in range(0, len(tokens), stride):
            chunk = " ".join(tokens[i:i + window]).strip()
            if chunk:
                docs.append({"text": chunk, "uni": uni})

    uni_names = sorted({d["uni"] for d in docs})
    print(f"📑 โหลดและ chunk เอกสาร: {len(docs)} ชิ้น จาก {len(uni_names)} มหาวิทยาลัย")

    # Build embeddings
    emb_list = []
    for idx, d in enumerate(docs, 1):
        if idx % 100 == 0:
            print(f"…ฝังค่าเวกเตอร์ {idx}/{len(docs)}")
        emb = client.embeddings.create(
            model=embed_model,
            input=d["text"]
        ).data[0].embedding
        emb_list.append(np.asarray(emb, dtype=np.float32))
    emb_matrix = np.vstack(emb_list)

    # Cache
    with open(cache_meta, "wb") as f:
        pickle.dump((docs, uni_names), f)
    np.save(cache_emb, emb_matrix)
    print("✅ สร้าง embeddings และบันทึก cache เสร็จ")

    return docs, emb_matrix, uni_names

docs, emb_matrix, uni_names = load_or_build_index(DOCS_FOLDER, CACHE_META, CACHE_EMB, EMBED_MODEL)

# =========================
# SEARCH HELPERS
# =========================
def top_k_indices(qvec: np.ndarray, k: int = 5, mask: np.ndarray = None) -> Tuple[List[int], np.ndarray]:
    """
    Cosine similarity search against emb_matrix
    """
    # Normalize cosine denominator with numerical stability
    denom = (np.linalg.norm(emb_matrix, axis=1) * (np.linalg.norm(qvec) + 1e-8)) + 1e-8
    sims = (emb_matrix @ qvec) / denom
    idx_sorted = np.argsort(sims)[::-1]
    if mask is not None:
        idx_sorted = [i for i in idx_sorted if mask[i]]
    return idx_sorted[:k], sims

def build_mask(message_lower: str) -> np.ndarray:
    mask = np.ones(len(docs), dtype=bool)

    # Filter by university name found in message
    uni_f = next((u for u in uni_names if u.lower() in message_lower), None)
    if uni_f:
        mask &= np.array([d["uni"] == uni_f for d in docs], dtype=bool)

    # Filter by รอบ 1 / Portfolio intent
    want_round1 = bool(ROUND1_PAT.search(message_lower))
    if want_round1:
        mask &= np.array([bool(ROUND1_PAT.search(d["text"].lower())) for d in docs], dtype=bool)

    return mask

# =========================
# GENERATION (with GPT‑5 fallback)
# =========================
def generate_with_fallback(system_prompt: str, context: str, user_message: str) -> str:
    """
    Try PREFERRED_MODELS in order; return first successful response text.
    """
    payload = [
        {"role": "system", "content": system_prompt},
        {"role": "system", "content": f"Context:\n{context}"},
        {"role": "user",   "content": user_message},
    ]
    last_err = None
    for mdl in PREFERRED_MODELS:
        try:
            resp = client.responses.create(model=mdl, input=payload)
            return resp.output_text
        except Exception as e:
            last_err = e
            print(f"⚠️ {mdl} failed: {e}")
    # all failed
    return "ขออภัย เกิดปัญหาในการประมวลผล กรุณาลองใหม่ภายหลัง"

# =========================
# ANSWER FUNCTION (RAG)
# =========================
def answer_fn(message: str, history=None):
    if history is None:
        history = []

    msg_low = message.lower()

    # Embed query
    q_emb = client.embeddings.create(model=EMBED_MODEL, input=message).data[0].embedding
    qvec = np.asarray(q_emb, dtype=np.float32)

    # Mask + search
    mask = build_mask(msg_low)
    top_idx, sims = top_k_indices(qvec, k=5, mask=mask)
    if len(top_idx) == 0:  # fallback if too strict filters
        top_idx, sims = top_k_indices(qvec, k=5)

    # Debug tops
    if len(top_idx):
        print("🔎 Top similarities:", [float(sims[i]) for i in top_idx])
        for i in top_idx:
            print(f"- [{docs[i]['uni']}] {docs[i]['text'][:100]}...")

    context = "\n---\n".join(f"[{docs[i]['uni']}] {docs[i]['text']}" for i in top_idx)

    # Generate answer (GPT‑5 fallback)
    ans = generate_with_fallback(SYSTEM_PROMPT, context, message)

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ans})
    return history, history

# =========================
# GRADIO UI
# =========================
with gr.Blocks() as demo:
    gr.Markdown("# 🎓 Admission Chatbot (RAG + GPT‑5 Fallback)")
    chatbot = gr.Chatbot(type="messages")
    inp = gr.Textbox(show_label=False, placeholder="พิมพ์คำถาม… (เช่น: มหาวิทยาลัยเชียงใหม่ คณะวิศวกรรมศาสตร์ รอบ 1 รับกี่คน?)")
    state = gr.State([])

    inp.submit(answer_fn, inputs=[inp, state], outputs=[chatbot, state])
    gr.Button("Clear").click(lambda: ([], []), None, [chatbot, state])

if __name__ == "__main__":
    demo.launch(share=False)


