import requests
from prompts import SYSTEM_PROMPT

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"

def chat_with_ollama(model, user_message, context="", history=None):
    """Panggil base model lokal melalui Ollama API."""
    history = history or []
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if context:
        messages.append({
            "role": "system",
            "content": "CATATAN DATA TOKO (gunakan sebagai sumber fakta):\n" + context
        })
    for item in history:
        if item.get("role") in ("user", "assistant"):
            messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": user_message})

    response = requests.post(
        OLLAMA_CHAT_URL,
        json={"model": model, "messages": messages, "stream": False},
        timeout=180
    )
    response.raise_for_status()
    payload = response.json()
    return payload["message"]["content"]
