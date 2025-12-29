# ===============================
# 1️⃣ IMPORTS
# ===============================
import nest_asyncio
import uvicorn
from fastapi import FastAPI, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List
import threading
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
from fastapi.middleware.cors import CORSMiddleware

# ===============================
# 2️⃣ NLTK SETUP
# ===============================
nltk.download('stopwords')
nltk.download('wordnet')

# ===============================
# 3️⃣ LOAD MODEL & TOKENIZER
# ===============================
model = tf.keras.models.load_model("rnn_sentiment_model.keras")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

lemm = WordNetLemmatizer()
stop_words = stopwords.words("english")
max_len = 40

# ===============================
# 4️⃣ HELPER FUNCTIONS
# ===============================
def preprocess_text(text):
    text = text.lower() if isinstance(text, str) else ''
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = ' '.join([lemm.lemmatize(word) for word in text.split() if word not in stop_words])
    return text

def predict_sentiment(title, review_text, class_name):
    text = preprocess_text(title) + ' ' + preprocess_text(review_text) + ' ' + preprocess_text(class_name)
    seq = tokenizer.texts_to_sequences([text])
    pad_seq = pad_sequences(seq, maxlen=max_len, padding='post', truncating='post')
    prob = float(model.predict(pad_seq, verbose=0)[0][0])
    
    if 0.4 <= prob <= 0.6:
        confidence = 'UNCERTAIN'
    else:
        confidence = 'CONFIDENT'

    if prob > 0.6:
        sentiment = "Positive"
    elif prob < 0.4:
        sentiment = "Negative"
    else:
        sentiment = "Uncertain"

    return {"sentiment": sentiment, "probability": round(prob,3), "confidence": confidence}

# ===============================
# 5️⃣ FASTAPI APP
# ===============================
app = FastAPI(title="Clothing Review Sentiment API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static HTML front-end
app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/")
def root():
    return FileResponse("review.html")

# Fake reviews DB for dropdown selection
reviews_db = [
    {"id": 1, "title": "Great jacket", "review_text": "I love the material and fit!", "class_name": "Jacket"},
    {"id": 2, "title": "Bad quality shoes", "review_text": "Soles broke after 2 weeks.", "class_name": "Shoes"},
    {"id": 3, "title": "Comfortable T-shirt", "review_text": "Soft and fits perfectly.", "class_name": "T-shirt"}
]

# Endpoint to fetch all reviews for dropdown
@app.get("/reviews")
def get_reviews():
    return reviews_db

# Endpoint to predict a review by ID (for dropdown selection)
@app.get("/predict/{review_id}")
def predict_by_id(review_id: int):
    review = next((r for r in reviews_db if r["id"] == review_id), None)
    if not review:
        return JSONResponse(status_code=404, content={"error": "Review not found"})
    
    result = predict_sentiment(review["title"], review["review_text"], review["class_name"])
    return {**review, **result}

# Generic POST endpoint for JSON review prediction
class ReviewInput(BaseModel):
    title: str
    review_text: str
    class_name: str

@app.post("/predict")
def predict_review(data: ReviewInput):
    return predict_sentiment(data.title, data.review_text, data.class_name)

# Batch review endpoint
class BatchReviewInput(BaseModel):
    reviews: List[ReviewInput]

@app.post("/predict_batch")
def predict_batch(data: BatchReviewInput):
    results = []
    for review in data.reviews:
        pred = predict_sentiment(review.title, review.review_text, review.class_name)
        results.append({**review.dict(), **pred})
    return {"results": results}

# Form endpoint for HTML forms
@app.post("/predict_form")
def predict_review_form(title: str = Form(...),
                        review_text: str = Form(...),
                        class_name: str = Form(...)):
    return predict_sentiment(title, review_text, class_name)

# ===============================
# 6️⃣ RUN FASTAPI IN NOTEBOOK
# ===============================
nest_asyncio.apply()

def run():
    uvicorn.run(app, host="127.0.0.1", port=8001)

thread = threading.Thread(target=run, daemon=True)
thread.start()
