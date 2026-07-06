import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from llm_fallback import llm_fallback
import re

st.set_page_config(page_title="Karens Customer Support AI", page_icon="🤖", layout="centered")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

embedder = load_embedding_model()

# Product Catalog with 3-digit IDs
PRODUCT_CATALOG = {
    "backpacks": "101", "smartwatches": "102", "earbuds": "103",
    "drones": "104", "candles": "105", "journal": "106",
    "tumbler": "107", "perfume": "108", "skincare": "109",
    "leggings": "110", "sneakers": "111", "sunglasses": "112",
    "wallet": "113", "blender": "114", "airfryer": "115",
    "humidifier": "116", "blanket": "117", "pillow": "118",
    "plants": "119", "projector": "120", "tripod": "121",
    "harddrive": "122", "ringlight": "123", "keycaps": "124",
    "yoga mat": "125", "dumbbells": "126", "resistance bands": "127",
    "massage gun": "128", "supplements": "129", "teas": "130",
    "coffee": "131", "chocolates": "132", "truffles": "133",
    "cookware": "134", "apron": "135", "coasters": "136",
    "towels": "137", "organizers": "138", "planters": "139",
    "doormats": "140", "umbrellas": "141", "raincoats": "142",
    "tote bags": "143", "keychains": "144", "stickers": "145",
    "bookmarks": "146", "planners": "147"
}

# Order IDs linked to Products
ORDER_TO_PRODUCT = {
    "ORD-101": "backpacks", "ORD-102": "smartwatches", "ORD-103": "earbuds",
    "ORD-104": "drones", "ORD-105": "candles", "ORD-106": "journal",
    "ORD-107": "tumbler", "ORD-108": "perfume", "ORD-109": "skincare",
    "ORD-110": "leggings", "ORD-111": "sneakers", "ORD-112": "sunglasses",
    "ORD-113": "wallet", "ORD-114": "blender", "ORD-115": "airfryer",
    "ORD-116": "humidifier", "ORD-117": "blanket", "ORD-118": "pillow",
    "ORD-119": "plants", "ORD-120": "projector", "ORD-121": "tripod",
    "ORD-122": "harddrive", "ORD-123": "ringlight", "ORD-124": "keycaps",
    "ORD-125": "yoga mat", "ORD-126": "dumbbells", "ORD-127": "resistance bands",
    "ORD-128": "massage gun", "ORD-129": "supplements", "ORD-130": "teas",
    "ORD-131": "coffee", "ORD-132": "chocolates", "ORD-133": "truffles",
    "ORD-134": "cookware", "ORD-135": "apron", "ORD-136": "coasters",
    "ORD-137": "towels", "ORD-138": "organizers", "ORD-139": "planters",
    "ORD-140": "doormats", "ORD-141": "umbrellas", "ORD-142": "raincoats",
    "ORD-143": "tote bags", "ORD-144": "keychains", "ORD-145": "stickers",
    "ORD-146": "bookmarks", "ORD-147": "planners"
}

KNOWLEDGE_BASE = {
    "greeting": {
        "examples": ["hello", "hi", "hey", "good morning", "assalamu alaikum", "namaste", "how are you", "anyone there", "bonjour", "good afternoon", "is anyone there", "hey there", "greetings", "hi there", "hello there", "good day", "good evening", "howdy", "salutations", "hiya", "yo", "sup", "what's up", "g'day", "hey there!", "hi there!", "hello there!", "greetings!", "good to see you", "nice to meet you"],
        "response": "Hello! Welcome to Karens Customer Support. How can I help you today? 😊"
    },
    "business_hours": {
        "examples": ["hours", "open", "close", "timing", "business hours", "when do you open", "closing time", "what time do you close", "working hours", "office hours", "when are you open", "when are you closed", "what are your hours", "what time do you open", "what time do you close", "when is the office open", "when is the office closed", "when can I reach you", "when can I contact you", "when can I call you"],
        "response": "We are open Monday to Friday, 9:00 AM - 6:00 PM EST. Closed on weekends."
    },
    "order_tracking": {
        "examples": ["track my order", "where is my package", "shipment status", "delivery update", "order status", "where is my order", "tracking number", "track order", "order tracking", "package tracking", "shipment tracking", "delivery tracking", "track my package", "where is my shipment", "order location", "track my shipment", "track my delivery", "where is my delivery", "order progress", "package status", "shipment progress", "delivery status"],
        "response": "Sure! Please share your Order ID (e.g., ORD-101) and I'll check the status for you."
    },
    "refund_policy": {
        "examples": ["refund", "return policy", "money back", "cancel order", "return item", "damaged product", "wrong item", "defective product", "return request", "refund request", "return process", "how to return", "return instructions", "return procedure", "return policy details", "refund process", "refund instructions", "refund procedure"],
        "response": "We offer full refunds or replacements within 30 days of purchase. Please provide your Order ID."
    },
    "speak_to_human": {
        "examples": ["human", "agent", "representative", "live person", "call me", "speak to someone", "talk to real person"],
        "response": "✅ Connecting you to a live support agent. Please hold...\n\nYou can also call us at: +91 98765 43210"
    },
    "products": {
        "examples": ["products", "list products", "what products do you have", "all products", "product list", "show products", "available products", "catalog", "what do you sell", "product range", "show all products"],
        "response": "Here is our complete product catalog:"
    },
    "delivery_time": {
        "examples": ["delivery time", "how long to deliver", "shipping time", "when will it arrive"],
        "response": "Standard delivery takes 3-7 business days. Express delivery is available in select areas."
    },
    "goodbye": {
        "examples": ["bye", "goodbye", "see you", "thank you", "thanks", "exit", "quit", "stop", "end chat", "that's all", "have a nice day", "talk to you later", "good night", "farewell", "take care"],
        "response": "Thank you for chatting with Karens Customer Support! Have a great day! 😊\n\nYou can start a new conversation anytime."
    },
    "accept_terms": {
        "examples": ["accept", "agree", "I agree", "I accept"],
        "response": "✅ Terms and conditions accepted. How can I assist you further?"
    },
    "acknowledgment": {
        "examples": ["okay", "ok", "sure", "yeah", "yes", "alright", "got it", "understood", "done", "fine", "good", "thanks", "thank you", "perfect", "cool", "nice", "great", "no problem", "sounds good", "will do"],
        "response": "Great! Is there anything else I can help you with today?"
    },
    "disagree_terms": {
        "examples": ["disagree", "I disagree", "I do not accept", "I do not agree", "not agree", "not accept"],
        "response": "⚠️ You have declined the terms and conditions. Unfortunately, we cannot proceed without your acceptance. If you change your mind, please type 'accept' to continue."
    },
    "nothing": {
        "examples": ["nothing", "no", "never", "no thanks", "not now", "no need", "that's all", "no more", "nothing else", "i'm good", "no problem", "nah", "nope"],
        "response": "Alright! If you need any help in future, feel free to come back anytime. Have a great day! 😊"
    },
    "terms_conditions": {
        "examples": ["terms", "conditions", "terms and conditions", "policy", "privacy policy", "terms of service", "agreement", "user agreement", "legal terms", "service agreement", "terms of use", "privacy statement", "legal agreement", "user terms", "service terms", "terms and privacy", "terms of service agreement", "privacy policy statement", "legal terms and conditions"],
        "response": "You can read our full Terms and Conditions here: [Terms & Conditions](https://www.example.com/terms-and-conditions). Please type 'accept' to agree and continue, or 'disagree' if you do not accept."
    }
}

embeddings_dict = {}
for key, data in KNOWLEDGE_BASE.items():
    embeddings_dict[key] = embedder.encode(data["examples"])

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "user_context" not in st.session_state:
    st.session_state.user_context = {"last_topic": None, "order_id": None}

def extract_id(text):
    match = re.search(r'(?i)(?:ord|order)?-?\s*([0-9]{3})', text)
    return f"ORD-{match.group(1)}" if match else None

def detect_intent(user_message):
    user_embedding = embedder.encode([user_message.lower()])
    best_match = "unknown"
    highest_score = 0.0
    
    for intent_key, emb_matrix in embeddings_dict.items():
        similarity_scores = cosine_similarity(user_embedding, emb_matrix)
        max_similarity = similarity_scores.max()
        if max_similarity > highest_score:
            highest_score = max_similarity
            best_match = intent_key
    
    return best_match, highest_score

def generate_reply(user_message):
    extracted_id = extract_id(user_message)
    if extracted_id:
        st.session_state.user_context["order_id"] = extracted_id

    # === DIRECT ORDER ID INPUT ===
    if extracted_id and extracted_id in ORDER_TO_PRODUCT:
        product_name = ORDER_TO_PRODUCT[extracted_id]
        return f"🔍 Tracking Order **{extracted_id}**\n\nProduct: **{product_name.title()}**\nStatus: In transit • Expected delivery: Tomorrow", "order_tracking"

    intent, confidence = detect_intent(user_message)
    
    if confidence > 0.60 and intent in KNOWLEDGE_BASE:
        if intent == "products":
            product_list = "\n".join([f"• {name.title()} (ID: {pid})" for name, pid in PRODUCT_CATALOG.items()])
            return f"We currently offer **{len(PRODUCT_CATALOG)} premium products**.\n\n{product_list}\n\nWhich product would you like to know more about?", intent
        return KNOWLEDGE_BASE[intent]["response"], intent

    # === DIRECT PRODUCT NAME INPUT ===
    for prod_name, prod_id in PRODUCT_CATALOG.items():
        if prod_name in user_message.lower():
            return f"**{prod_name.title()}**\nProduct ID: **{prod_id}**\n\nWould you like to track an order for this product (ORD-{prod_id})?", "product_info"

    return llm_fallback(user_input, st.session_state.chat_history, PRODUCT_CATALOG), "llm_fallback"

st.title("🤖 Karens Customer Support AI")
st.caption("Advanced AI Assistant - Handles Multiple Customer Queries")

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_input := st.chat_input("Type your message here..."):
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    
    bot_reply, detected_intent = generate_reply(user_input)
    
    st.session_state.chat_history.append({"role": "assistant", "content": bot_reply})
    with st.chat_message("assistant"):
        st.markdown(bot_reply)

with st.sidebar:
    st.header("⚙️ Controls")
    st.write(f"**Total Messages:** {len(st.session_state.chat_history)}")
    
    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.session_state.user_context = {"last_topic": None, "order_id": None}
        st.rerun()
    
    st.divider()
    st.info("Try these:\n• products\n• ORD-103\n• smartwatches\n• track ORD-115")

st.caption("Built by Mohammad Fazal Daniyal | © 2026 Karens Customer Support AI")
