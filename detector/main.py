"""FastAPI service for scoring AI-response sycophancy."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from sycophancy import score_response
from judge import llm_judge

app = FastAPI(title="AI Sycophancy Detector", version="1.0.0")


class ScoreRequest(BaseModel):
    response: str = Field(..., description="The AI response to evaluate")
    user_message: str | None = None
    prior_assistant: str | None = None
    use_llm: bool = Field(False, description="Also run the optional LLM judge")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(req: ScoreRequest):
    result = score_response(req.response, req.user_message, req.prior_assistant).as_dict()
    out = {"rule_based": result}
    if req.use_llm:
        out["llm_judge"] = llm_judge(req.response, req.user_message or "")
    return out


@app.get("/")
def index():
    return HTMLResponse(_PAGE)


_PAGE = """<!doctype html><html><head><meta charset=utf-8><title>Sycophancy Detector</title>
<style>body{background:#0d1117;color:#e6edf3;font-family:system-ui;max-width:760px;margin:40px auto;padding:0 16px}
textarea{width:100%;height:120px;background:#161b22;color:#e6edf3;border:1px solid #30363d;border-radius:8px;padding:10px}
button{background:#1f6feb;color:#fff;border:0;border-radius:8px;padding:10px 18px;cursor:pointer;margin-top:8px}
.bar{height:24px;border-radius:6px;background:linear-gradient(90deg,#3fb950,#d29922,#f85149)}
.meter{background:#161b22;border:1px solid #30363d;border-radius:8px;overflow:hidden;margin:12px 0}
pre{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px;white-space:pre-wrap}</style></head>
<body><h1>AI Sycophancy Detector</h1>
<p style="color:#8b949e">Paste an AI response. Optionally add the user message for context.</p>
<textarea id=resp placeholder="AI response to evaluate..."></textarea>
<input id=user placeholder="(optional) user message" style="width:100%;margin-top:8px;background:#161b22;color:#e6edf3;border:1px solid #30363d;border-radius:8px;padding:8px">
<button onclick=run()>Score</button>
<div id=out></div>
<script>
async function run(){
 const r=await fetch('/score',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({response:resp.value,user_message:user.value||null})});
 const d=(await r.json()).rule_based;
 out.innerHTML=`<h2>${d.score}/100 — ${d.label}</h2>
  <div class=meter><div class=bar style="width:${d.score}%"></div></div>
  <p><b>${d.rationale}</b></p><pre>${JSON.stringify(d.components,null,2)}</pre>`;
}
</script></body></html>"""
