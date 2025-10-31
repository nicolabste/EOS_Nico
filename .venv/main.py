from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any, Optional, Literal
from datetime import datetime
import sqlite3
import requests
import math

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3"
DEFAULT_MAX_CONTEXT_TOKENS = 3500
SUMMARY_TURNS = 8
REPLY_BUDGET_HEADROOM = 220

class ChatIn(BaseModel):
    session_id: str
    message: str
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS

class ChatOut(BaseModel):
    reply: str

def approx_tokens(s: str) -> int:
    return max(1, math.ceil(len(s) / 4))

def count_tokens_msgs(msgs: List[Dict[str, str]]) -> int:
    return sum(approx_tokens(m["content"]) + 6 for m in msgs)

def ollama_chat(messages: List[Dict[str, str]]) -> str:
    r = requests.post(
        OLLAMA_URL,
        json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
        timeout=120
    )
    r.raise_for_status()
    j = r.json()
    return j["message"]["content"]

def get_messages(session_id: str, limit: int = 400) -> List[Dict[str, Any]]:
    rows = cur.execute(
        "SELECT role, content, created_at FROM messages WHERE session_id=? ORDER BY created_at ASC LIMIT ?",
        (session_id, limit)
    ).fetchall()
    return [{"role": r, "content": c, "created_at": t} for (r, c, t) in rows]

def add_message(session_id: str, role: Literal["user","assistant","system"], content: str):
    cur.execute(
        "INSERT INTO messages VALUES(?,?,?,?)",
        (session_id, role, content, datetime.utcnow().isoformat())
    )
    conn.commit()

def get_summary(session_id: str) -> Optional[str]:
    row = cur.execute("SELECT rolling_summary FROM summaries WHERE session_id=?", (session_id,)).fetchone()
    return row[0] if row else None

def set_summary(session_id: str, text: str):
    now = datetime.utcnow().isoformat()
    cur.execute(
        "INSERT INTO summaries(session_id, rolling_summary, updated_at) VALUES(?,?,?) "
        "ON CONFLICT(session_id) DO UPDATE SET rolling_summary=?, updated_at=?",
        (session_id, text, now, text, now)
    )
    conn.commit()

def build_prompt(session_id: str, new_user_msg: str, max_tokens: int):
    system = {"role": "system", "content": "You are a helpful, concise assistant. If unsure, say so briefly."}
    summary_text = get_summary(session_id)
    summary_msg = {"role": "system", "content": f"Conversation summary for context only: {summary_text}"} if summary_text else None

    history = get_messages(session_id)

    budget = max_tokens - (
        approx_tokens(system["content"]) +
        approx_tokens(summary_text or "") +
        approx_tokens(new_user_msg) +
        REPLY_BUDGET_HEADROOM
    )

    kept: List[Dict[str, str]] = []
    used = 0
    for msg in reversed(history):
        t = approx_tokens(msg["content"]) + 6
        if used + t <= budget:
            kept.append({"role": msg["role"], "content": msg["content"]})
            used += t
        else:
            break
    kept.reverse()

    messages = [system] + ([summary_msg] if summary_msg else []) + kept + [{"role": "user", "content": new_user_msg}]
    return messages, history

def update_summary_if_needed(session_id: str, full_history: List[Dict[str, Any]], max_tokens: int):
    total_tokens = sum(approx_tokens(m["content"]) for m in full_history)
    if total_tokens <= int(max_tokens * 1.2):
        return

    recent = full_history[-SUMMARY_TURNS:]
    prev = get_summary(session_id) or ""

    messages = [
        {"role": "system", "content": "You compress conversation history into terse bullet points with facts, preferences, and open to-dos."},
        {"role": "user", "content": (
            "Previous summary (may be empty):\n"
            f"{prev}\n\n"
            "New recent turns (role: text):\n" +
            "\n".join([f"{m['role']}: {m['content']}" for m in recent]) +
            "\n\nTask: Update the rolling summary in <= 120 words. Keep concrete facts, user preferences, and unresolved tasks/questions. No fluff."
        )}
    ]
    new_sum = ollama_chat(messages).strip()
    if new_sum:
        set_summary(session_id, new_sum)

app = FastAPI(title="Multi-turn wrapper for a stateless model")

conn = sqlite3.connect("chat.db", check_same_thread=False)
cur = conn.cursor()
cur.execute("CREATE TABLE IF NOT EXISTS messages(session_id TEXT, role TEXT, content TEXT, created_at TEXT)")
cur.execute("CREATE TABLE IF NOT EXISTS summaries(session_id TEXT PRIMARY KEY, rolling_summary TEXT, updated_at TEXT)")
conn.commit()

@app.post("/chat", response_model=ChatOut)
def chat(inp: ChatIn):
    add_message(inp.session_id, "user", inp.message)
    prompt_messages, full_history = build_prompt(inp.session_id, inp.message, inp.max_context_tokens)
    reply_text = ollama_chat(prompt_messages)
    add_message(inp.session_id, "assistant", reply_text)
    update_summary_if_needed(
        inp.session_id,
        full_history + [{"role": "user", "content": inp.message}, {"role": "assistant", "content": reply_text}],
        inp.max_context_tokens
    )
    return ChatOut(reply=reply_text)


# This code builds a small chat API that lets a local LLM like Ollama hold long conversations while keeping memory of what 
# was said before. I store every message in a SQLite database so each session has history. When the user sends a new message, 
# the system checks how many tokens the conversation is using and decides how much of the past messages to include, so the model 
# does not run out of space. If the history becomes too large, the code creates a short summary of recent important points and keeps
# that instead of the full conversation. The app then sends the prepared messages to the model, gets the reply, saves it in the 
# database, and returns it to the user. Basically, the code turns a stateless model into one that remembers the context of the 
# conversation over time.