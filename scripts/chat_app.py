"""A local chat page for the trained models: open http://127.0.0.1:7860 in your browser.

    uv run python scripts/chat_app.py            (or: make chat)

Everything runs on this computer. A menu on the page picks the model for each question:

- Track B, the fine-tuned Qwen2.5-1.5B (default). It runs in Ollama when its `insurellm` model
  exists (built from artifacts/runs/hf_sft with ollama/Modelfile; on a GPU, a few seconds per
  answer), otherwise in PyTorch from artifacts/runs/hf_sft (CPU: one to a few minutes per
  answer, about 3 GB of RAM in bfloat16).
- Track A, the 100M model trained from scratch, if artifacts/runs/slm_hf exists (download it
  from the Modal volume after `slm-export`). PyTorch on the CPU, about 400 MB of RAM, loaded
  the first time it is picked. It was not trained on small talk, so greetings get a fixed reply.

The search index comes from artifacts/corpus. Python's standard library serves the page, so
nothing extra is installed, and the server listens on 127.0.0.1 only, so other machines can't
reach it.
"""

import argparse
import json
import os
import re
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from insurellm.config import CORPUS_DIR, DATA_DIR, RUNS_DIR
from insurellm.prompts import (
    CLOSED_BOOK_SYSTEM,
    RAG_SYSTEM,
    closed_book_user_prompt,
    rag_user_prompt,
)

# Greetings and chit-chat go to the model WITHOUT policy passages, with a conversational
# instruction, and the model writes the reply. (With passages it was trained to answer only
# from them, so "hi" plus three unrelated passages gives INSUFFICIENT_CONTEXT.) A question is
# treated as chit-chat if it looks like a greeting, or if even the best-matching passage is a
# weak match: greetings score 0.54-0.62 here, insurance questions 0.69 and up.
SMALL_TALK = re.compile(
    r"^\s*(hi+|hello|hey|namaste|good (morning|afternoon|evening)|thanks?|thank you|"
    r"ok(ay)?|bye|who are you\??|what can you do\??|what do you know\??|help)[\s!.?]*$",
    re.IGNORECASE,
)
MIN_DOC_SCORE = 0.65
CHAT_SYSTEM = (
    "You are InsureLLM, a friendly assistant fine-tuned on insurance documents: Indian policies "
    "(Arogya Sanjeevani, Corona Kavach, Saral Jeevan Bima, Saral Pension, Bharat Griha Raksha, "
    "fire, private car and travel insurance, the IRDAI health master circular) and US documents "
    "(flood insurance, crop insurance, Medicare). Reply briefly and naturally. If the user "
    "greets you, greet them back and invite them to ask about these insurance policies."
)
# Track A's instruction data has no small talk, so it answers greetings with nonsense.
TRACK_A_SMALL_TALK = (
    "Hello! I'm the Track A model, a 100M-parameter model trained from scratch on insurance "
    "documents. I can only answer questions about the policies, so please ask one."
)
TRACKS = {
    "b": "Track B: fine-tuned Qwen2.5-1.5B",
    "a": "Track A: 100M model trained from scratch",
}

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>InsureLLM</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { font-family: system-ui, sans-serif; max-width: 860px; margin: 0 auto; padding: 24px;
         color: #1d1d1f; background: #fafafa; }
  h1 { margin: 0 0 4px; font-size: 24px; } .sub { color: #666; margin: 0 0 20px; }
  #log { display: flex; flex-direction: column; gap: 14px; margin-bottom: 18px; }
  .msg { padding: 12px 14px; border-radius: 10px; line-height: 1.45; white-space: pre-wrap; }
  .you { background: #e8f0fe; align-self: flex-end; max-width: 80%; }
  .bot { background: #fff; border: 1px solid #e3e3e3; }
  .refuse { border-color: #f0c36d; background: #fffaf0; }
  .meta { color: #777; font-size: 13px; margin-top: 8px; }
  details { margin-top: 8px; font-size: 13px; } summary { cursor: pointer; color: #555; }
  .passage { background: #f6f6f6; padding: 8px; border-radius: 6px; margin: 6px 0;
             white-space: pre-wrap; }
  form { display: flex; gap: 8px; } textarea { flex: 1; font: inherit; padding: 10px;
         border-radius: 8px; border: 1px solid #ccc; resize: vertical; min-height: 44px; }
  button { font: inherit; padding: 10px 16px; border-radius: 8px; border: 0; background: #1a73e8;
           color: #fff; cursor: pointer; } button:disabled { background: #9ab; cursor: wait; }
  .examples { display: flex; flex-wrap: wrap; gap: 6px; margin: 12px 0; }
  .examples button { background: #eee; color: #333; font-size: 13px; padding: 6px 10px; }
  label { font-size: 14px; color: #444; }
</style></head><body>
<h1>InsureLLM</h1>
<p class="sub">Ask about the Indian and US insurance documents the model was trained on.
Runs only on this computer.</p>
<div class="examples" id="examples"></div>
<div id="log"></div>
<form id="f">
  <textarea id="q" placeholder="e.g. What co-payment applies under Arogya Sanjeevani?"></textarea>
  <button id="send">Ask</button>
</form>
<p><label>Model: <select id="model"></select></label></p>
<p><label><input type="checkbox" id="rag" checked> Look up the policy documents first
(recommended: the model was trained to answer from them)</label></p>
<script>
const log = document.getElementById("log"), q = document.getElementById("q"),
      send = document.getElementById("send"), rag = document.getElementById("rag"),
      model = document.getElementById("model");
function add(cls, text) {
  const d = document.createElement("div"); d.className = "msg " + cls; d.textContent = text;
  log.appendChild(d); d.scrollIntoView({behavior: "smooth"}); return d;
}
async function ask(question) {
  if (!question.trim() || send.disabled) return;
  add("you", question); q.value = ""; send.disabled = true;
  const bot = add("bot", "Thinking...");
  try {
    const r = await fetch("/api/ask", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question, rag: rag.checked, model: model.value})});
    const a = await r.json();
    if (a.error) throw new Error(a.error);
    const refused = a.answer.trim() === "INSUFFICIENT_CONTEXT";
    bot.textContent = refused
      ? "I can't find the answer in the documents I have (INSUFFICIENT_CONTEXT)." : a.answer;
    if (refused) bot.classList.add("refuse");
    const meta = document.createElement("div"); meta.className = "meta";
    const used = a.mode === "chat" ? "Chat reply from the model (no documents needed)"
      : a.mode === "fixed" ? "Fixed reply: this model was not trained on small talk"
      : a.sources.length ? "Sources: " + a.sources.join(", ") : "No documents used";
    meta.textContent = a.model + " · " + used + " · " + a.seconds + " s";
    bot.appendChild(meta);
    if (a.passages.length) {
      const det = document.createElement("details");
      const sum = document.createElement("summary");
      sum.textContent = "Show the passages the model read";
      det.appendChild(sum);
      a.passages.forEach((p, i) => {
        const d = document.createElement("div"); d.className = "passage";
        d.textContent = "[" + (i + 1) + "] " + a.sources[i] + "\\n" + p; det.appendChild(d);
      });
      bot.appendChild(det);
    }
  } catch (e) { bot.textContent = "Error: " + e.message; }
  send.disabled = false; q.focus();
}
document.getElementById("f").onsubmit = e => { e.preventDefault(); ask(q.value); };
q.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(q.value); }
});
fetch("/api/models").then(r => r.json()).then(list => list.forEach(m => {
  const o = document.createElement("option"); o.value = m.id; o.textContent = m.label;
  model.appendChild(o);
}));
fetch("/api/examples").then(r => r.json()).then(list => list.forEach(t => {
  const b = document.createElement("button"); b.type = "button"; b.textContent = t;
  b.onclick = () => ask(t); document.getElementById("examples").appendChild(b);
}));
</script></body></html>"""


OLLAMA = "http://127.0.0.1:11434"


class OllamaChat:
    """The model served by Ollama (GPU if it fits), with the same complete() as HFChat.
    Greedy decoding and the model's chat format come from ollama/Modelfile."""

    def __init__(self, name: str):
        self.name = name
        tags = json.load(urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=5))["models"]
        if not any(m["name"].split(":")[0] == name for m in tags):
            raise RuntimeError(
                f"Ollama has no model {name!r}: ollama create (see ollama/Modelfile)"
            )

    def complete(self, system: str, user: str, max_new_tokens: int = 300) -> str:
        body = {
            "model": self.name,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "repeat_penalty": 1, "num_predict": max_new_tokens},
        }
        req = urllib.request.Request(
            f"{OLLAMA}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        return json.load(urllib.request.urlopen(req, timeout=600))["message"]["content"].strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default=str(RUNS_DIR / "hf_sft"), help="Track B model folder")
    p.add_argument(
        "--slm-model",
        default=str(RUNS_DIR / "slm_hf"),
        help="Track A model folder (from slm-export); offered on the page if it exists",
    )
    p.add_argument("--port", type=int, default=7860)
    p.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "ollama", "hf"],
        help="auto: Ollama if its model exists, else PyTorch (hf) from --model",
    )
    p.add_argument("--ollama-model", default="insurellm")
    p.add_argument("--k", type=int, default=3, help="passages per question (3, as in training)")
    p.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float32"],
        help="bfloat16 needs ~3 GB of RAM for a 1.5B model, float32 ~6 GB (faster on some CPUs)",
    )
    a = p.parse_args()

    if not (CORPUS_DIR / "chunks.jsonl").exists():
        raise SystemExit(
            f"missing {CORPUS_DIR / 'chunks.jsonl'}: download it from the Modal volume"
        )
    torch.set_num_threads(os.cpu_count() or 4)
    from insurellm.rag import Retriever

    t0 = time.time()
    llm = None
    if a.backend in ("auto", "ollama"):
        try:
            llm = OllamaChat(a.ollama_model)
            print(f"model: Ollama {a.ollama_model!r} (GPU if it fits)")
        except Exception as e:
            if a.backend == "ollama":
                raise SystemExit(f"Ollama: {e}. Start Ollama, or use --backend hf") from e
            print(f"Ollama not available ({e}); using PyTorch")
    if llm is None:
        if not os.path.exists(a.model):
            raise SystemExit(f"missing {a.model}: download it from the Modal volume first")
        from insurellm.finetune import HFChat

        print(f"loading the model from {a.model} (about a minute)...")
        llm = HFChat(a.model, getattr(torch, a.dtype))
        print(f"model: PyTorch on {llm.model.device}")
    retriever = Retriever()
    print(f"ready in {time.time() - t0:.0f} s")
    examples = [
        json.loads(x)["question"] for x in (DATA_DIR / "eval.jsonl").read_text().splitlines()
    ]
    lock = threading.Lock()  # one answer at a time: the model is not thread-safe
    models = {"b": llm}
    available = ["b"] + (["a"] if os.path.exists(a.slm_model) else [])
    print("Track A: " + (a.slm_model if "a" in available else f"not offered (no {a.slm_model})"))

    def get_model(track: str):
        """The model for a track; Track A is loaded on first use (call with `lock` held)."""
        if track not in models:
            from insurellm.finetune import HFChat

            print(f"loading Track A from {a.slm_model}...")
            models[track] = HFChat(a.slm_model, torch.float32)  # 100M: fp32 is fast on a CPU
        return models[track]

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE, "text/html")
            elif self.path == "/api/examples":
                self._send(200, examples[:6] + examples[-1:])  # Indian, US and the unanswerable one
            elif self.path == "/api/models":
                self._send(200, [{"id": t, "label": TRACKS[t]} for t in available])
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/ask":
                return self._send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                question = str(req.get("question", "")).strip()[:1000]
                if not question:
                    return self._send(400, {"error": "empty question"})
                track = str(req.get("model", "b"))
                if track not in available:
                    return self._send(400, {"error": f"unknown model {track!r}"})
                start = time.time()
                with lock:
                    llm = get_model(track)
                    hits = retriever.search(question, a.k) if req.get("rag", True) else []
                    chat = bool(SMALL_TALK.match(question)) or bool(
                        hits and hits[0]["score"] < MIN_DOC_SCORE
                    )
                    if chat and track == "a":
                        hits, text = [], TRACK_A_SMALL_TALK
                    elif chat:  # the model answers as a chat assistant, without passages
                        hits = []
                        text = llm.complete(CHAT_SYSTEM, question, max_new_tokens=150)
                    elif hits:
                        text = llm.complete(
                            RAG_SYSTEM, rag_user_prompt(question, [h["text"] for h in hits])
                        )
                    else:
                        hits = []
                        text = llm.complete(CLOSED_BOOK_SYSTEM, closed_book_user_prompt(question))
                print(f"[{time.time() - start:.0f} s] [{track}] {question!r} -> {text[:80]!r}")
                if chat:
                    mode = "fixed" if track == "a" else "chat"
                else:
                    mode = "documents" if hits else "no documents"
                self._send(
                    200,
                    {
                        "answer": text,
                        "sources": [f"{h['doc']} p.{h['page']}" for h in hits],
                        "passages": [h["text"] for h in hits],
                        "seconds": round(time.time() - start, 1),
                        "mode": mode,
                        "model": TRACKS[track],
                    },
                )
            except Exception as e:  # shown in the page instead of a dropped connection
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, *args):  # keep the console to one line per question
            pass

    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"open http://127.0.0.1:{a.port} in your browser (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
