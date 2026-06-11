import json
import os
import re
from flask import Flask, request, jsonify, render_template
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from thefuzz import process as fuzz_process
import numpy as np

app = Flask(__name__)

# ─────────────────────────────────────────────
# Load knowledge base from JSON
# ─────────────────────────────────────────────
with open("admission_data.json", "r", encoding="utf-8") as f:
    KNOWLEDGE_BASE = json.load(f)

# ─────────────────────────────────────────────
# Intent Map
# ─────────────────────────────────────────────
INTENT_MAP = {
    "admission_criteria": [
        "admission criteria", "criteria for admission", "admission requirements",
        "what are the requirements", "requirements for admission", "how to get admitted",
        "what is needed for admission", "admission standards", "admission conditions",
        "entry requirements", "criteria", "what do i need to get admitted"
    ],
    "eligibility": [
        "am i eligible", "eligibility", "who can apply", "can i apply",
        "what qualifications are needed", "qualification required",
        "do i qualify", "minimum qualification", "required qualification",
        "academic eligibility", "am i qualified", "are there eligibility criteria"
    ],
    "fee_structure": [
        "fee", "fees", "fee structure", "tuition fee", "semester fee",
        "how much does it cost", "cost of study", "tuition charges",
        "semester expenses", "how much to pay", "study cost", "payment",
        "how much is the fee", "what are the charges", "how much money",
        "pay for studies", "how much do i need to pay", "what is the cost",
        "what does it cost", "program cost", "total fee"
    ],
    "scholarships": [
        "scholarship", "scholarships", "financial aid", "fee waiver",
        "financial assistance", "merit scholarship", "need based",
        "how to get scholarship", "funding", "discount on fee",
        "monetary help", "stipend", "are there scholarships", "any scholarship"
    ],
    "application_process": [
        "how to apply", "application process", "apply for admission",
        "steps to apply", "application steps", "admission procedure",
        "how do i apply", "what is the process", "procedure for admission",
        "apply", "application", "how can i apply", "what is the application process"
    ],
    "deadlines": [
        "deadline", "deadlines", "last date", "when to apply",
        "application deadline", "closing date", "when is the last date",
        "final date to apply", "submission deadline", "apply by when",
        "what are the deadlines", "when does admission open", "admission schedule"
    ],
    "degree_programs": [
        "degree programs", "programs offered", "what programs", "which degree",
        "courses offered", "programs available", "what can i study",
        "available degrees", "bs programs", "electrical engineering program",
        "biomedical engineering program", "which courses", "what degrees",
        "what programs are available"
    ],
    "course_outlines": [
        "course outline", "subjects", "syllabus", "curriculum",
        "what subjects are taught", "course list", "course details",
        "what will i study", "course content", "coursework", "subjects offered",
        "what is in the curriculum"
    ],
    "career_prospects": [
        "career", "careers", "job", "jobs", "career prospects",
        "what jobs", "future career", "employment", "job opportunities",
        "what can i do after", "work after graduation", "career options",
        "placement", "industry", "scope", "career after degree"
    ],
    "faculty": [
        "faculty", "teachers", "professors", "staff", "teaching staff",
        "who are the teachers", "how many professors", "faculty members",
        "academic staff", "instructors", "lecturers", "who teaches"
    ],
    "labs": [
        "lab", "labs", "laboratory", "laboratories", "lab facilities",
        "research lab", "engineering lab", "what labs are available",
        "practical labs", "lab equipment", "lab resources", "laboratory facilities"
    ],
    "facilities": [
        "facilities", "facility", "campus facilities", "amenities",
        "what facilities", "department facilities", "campus resources",
        "infrastructure", "what does campus have", "student facilities",
        "what amenities"
    ],
    "required_documents": [
        "documents required", "required documents", "what documents",
        "documents needed", "paperwork", "what to submit",
        "which documents", "documents for application", "needed documents",
        "what papers do i need"
    ],
    "contact": [
        "contact", "contact us", "phone number", "email address",
        "how to contact", "office address", "department contact",
        "reach out", "get in touch", "where is the office", "office hours",
        "how do i contact", "contact information"
    ],
    "merit_calculation": [
        "merit", "merit calculation", "how merit is calculated",
        "merit formula", "aggregate calculation", "how aggregate is made",
        "merit criteria", "how is merit determined", "merit list"
    ],
    "intake": [
        "intake", "seats", "how many seats", "batch size",
        "number of students", "how many students admitted", "seat availability",
        "total seats", "seats available"
    ],
    "faq": [
        "faq", "frequently asked", "common questions",
        "transfer", "hostel", "evening program", "can i transfer",
        "is there hostel", "common query", "general questions"
    ]
}

# ─────────────────────────────────────────────
# Build flat phrase → intent lookup for fuzzy
# ─────────────────────────────────────────────
ALL_PHRASES = {}
for key, phrases in INTENT_MAP.items():
    for p in phrases:
        ALL_PHRASES[p] = key

# ─────────────────────────────────────────────
# TF-IDF vectoriser
# ─────────────────────────────────────────────
intent_keys = list(INTENT_MAP.keys())
intent_documents = [" ".join(phrases) for phrases in INTENT_MAP.values()]

vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
tfidf_matrix = vectorizer.fit_transform(intent_documents)


def preprocess(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def find_best_intent(user_query: str):
    cleaned = preprocess(user_query)

    # 1. TF-IDF cosine similarity
    query_vec = vectorizer.transform([cleaned])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    best_idx  = int(np.argmax(scores))
    best_score = float(scores[best_idx])

    if best_score >= 0.15:
        return intent_keys[best_idx], best_score

    # 2. Fuzzy string matching fallback
    match, fuzz_score = fuzz_process.extractOne(cleaned, list(ALL_PHRASES.keys()))
    if fuzz_score >= 65:
        return ALL_PHRASES[match], fuzz_score / 100.0

    return None, best_score


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"response": "Please type a question."})

    intent, score = find_best_intent(user_message)

    if intent and intent in KNOWLEDGE_BASE:
        response = KNOWLEDGE_BASE[intent]
    else:
        response = (
            "I couldn't find that information in the admission knowledge base. "
            "Please contact the department office for further assistance."
        )

    return jsonify({"response": response, "intent": intent, "score": round(score, 3)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
