# 🎓 University Admission Chatbot

A professional AI-powered admission assistant for university departments. Students can ask questions about admission criteria, fees, programs, scholarships, and more — in natural language.

---

## 📁 Project Structure

```
admission-chatbot/
│
├── app.py                  ← Flask backend + NLP logic
├── admission_data.json     ← ✏️  ALL your info goes here (edit freely)
├── requirements.txt
├── Procfile                ← for Render / Railway deployment
│
├── templates/
│   └── index.html          ← frontend HTML
│
└── static/
    ├── css/style.css       ← styling
    └── js/chat.js          ← chat logic
```

---

## ⚡ Local Setup (5 minutes)

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the server

```bash
python app.py
```

### 3. Open in browser

```
http://localhost:5000
```

---

## ✏️ How to Update Admission Information

**Only edit `admission_data.json`** — you never need to touch any code.

Open the file and replace the placeholder text with your real data:

```json
{
  "fee_structure": "BS EE: PKR 45,000 per semester ...",
  "deadlines": "Fall intake closes July 31 ...",
  ...
}
```

Save the file and restart the server — done.

---

## 🚀 Deployment

### Option A — Render.com (Recommended, Free tier)

1. Push your project to a GitHub repository.
2. Go to [render.com](https://render.com) → **New Web Service**
3. Connect your GitHub repo.
4. Set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT`
   - **Environment:** Python 3
5. Click **Deploy**.
6. Your URL will be: `https://your-app-name.onrender.com`

### Option B — Railway.app

1. Push to GitHub.
2. Go to [railway.app](https://railway.app) → **New Project → Deploy from GitHub**
3. Select your repo.
4. Railway auto-detects the Procfile. Click **Deploy**.
5. Your URL will be shown in the Railway dashboard.

---

## 📱 QR Code for Mobile Access

Once deployed:

1. Copy your deployed URL (e.g. `https://your-app.onrender.com`)
2. Visit [qr-code-generator.com](https://www.qr-code-generator.com) or [qrcode-monkey.com](https://www.qrcode-monkey.com)
3. Paste your URL and download the QR code image
4. Print it and display it on your department notice board

Students scan → chatbot opens instantly on mobile.

---

## 🧠 NLP Approach

The chatbot uses **TF-IDF vectorisation with cosine similarity** — no external AI API required.

- Each knowledge base key maps to a set of natural-language trigger phrases
- User input is transformed into a TF-IDF vector
- Cosine similarity finds the closest intent
- Works with rephrased questions, synonyms, and different sentence structures

Examples that all map to `fee_structure`:
- "What is the fee?"
- "How much do I need to pay?"
- "Tell me the tuition charges"
- "What are the semester expenses?"

---

## 🔧 Customisation

| What to change | Where |
|---|---|
| Admission info | `admission_data.json` |
| Add a new topic | Add key to `admission_data.json` + entry in `INTENT_MAP` in `app.py` |
| University name in header | `templates/index.html` |
| Color scheme | `static/css/style.css` (edit CSS variables at top) |
| Quick topic buttons | `templates/index.html` (`.chip` buttons) |

---

## 📋 Requirements

- Python 3.9+
- Flask 3.x
- scikit-learn (for TF-IDF + cosine similarity)
- No database, no login, no API keys needed
