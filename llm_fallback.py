import requests
import streamlit as st

def llm_fallback(user_message, chat_history, product_catalog, model="gpt-oss:120b-cloud"):
    context = "\n".join([f'{m["role"]}: {m["content"]}' for m in chat_history[-6:]])
    prompt = f"""You are Karens Customer Support AI. Products: {list(product_catalog.keys())}
{context}
Customer: {user_message}
Reply briefly."""

    with st.spinner("Karen is typing..."):
        try:
            resp = requests.post(
                "https://ollama.com/api/chat",
                headers={"Authorization": f"Bearer {st.secrets['OLLAMA_API_KEY']}"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False},
                timeout=30
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        except Exception as e:
            st.error(f"Debug: {e}")
            return ""