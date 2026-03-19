from flask import Flask, request, jsonify, render_template, redirect, url_for, send_from_directory, session
from flask_cors import CORS
import pickle
import pandas as pd
import os
import hashlib
import certifi
from datetime import datetime
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "fraudshield-secret-change-in-production")
CORS(app)

model = None
FEATURES = []

try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    FEATURES = list(model.feature_names_in_)
    print("? Model loaded successfully")
except FileNotFoundError:
    print("??  model.pkl not found ? run train_model.py first")
except Exception as e:
    print(f"??  Model load error: {e}")

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")

try:
    client = MongoClient(
        MONGODB_URI,
        tls=True,
        tlsCAFile=certifi.where(),
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=5000
    )
    client.admin.command("ping")
    db = client.get_database(os.getenv("MONGODB_DB", "fraud_db"))
    predictions_col = db.get_collection("predictions")
    users_col = db.get_collection("users")
    print("? MongoDB connected")
except Exception as e:
    print(f"??  MongoDB not available: {e}")
    predictions_col = None
    users_col = None

FRONTEND = os.path.join(os.path.dirname(__file__), '..', 'frontend')
STATIC_DIR = os.path.join(os.path.dirname(__file__), '..', 'static')

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if "username" not in session:
            return redirect(url_for("home"))
        return f(*args, **kwargs)
    return decorated

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory(STATIC_DIR, filename)

@app.route("/")
def home():
    if "username" in session:
        return redirect(url_for("dashboard"))
    return render_template("login.html")

@app.route("/dashboard")
@login_required
def dashboard():
    return send_from_directory(FRONTEND, "index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email    = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        if not username or not email or not password:
            return send_from_directory(FRONTEND, "register.html")
        if users_col is None:
            return render_template("login.html", error="Database unavailable. Please try again later.")
        if users_col.find_one({"username": username}):
            return render_template("login.html", error="Username already exists. Please log in.")
        users_col.insert_one({"username": username, "email": email, "password": hash_password(password), "created_at": datetime.utcnow()})
        session["username"] = username
        return redirect(url_for("dashboard"))
    return send_from_directory(FRONTEND, "register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if users_col is None:
            return render_template("login.html", error="Database unavailable. Please try again later.")
        user = users_col.find_one({"username": username, "password": hash_password(password)})
        if user:
            session["username"] = username
            return redirect(url_for("dashboard"))
        else:
            return render_template("login.html", error="Invalid username or password")
    return redirect(url_for("home"))

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))

@app.route("/predict", methods=["POST"])
@login_required
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Run train_model.py first."}), 503
    data = request.json
    df = pd.DataFrame([[data.get(col, 0) for col in FEATURES]], columns=FEATURES)
    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]
    if predictions_col is not None:
        try:
            doc = {k: (v if not pd.isna(v) else None) for k, v in data.items()}
            doc.update({"Fraud": int(pred), "Probability": float(prob), "timestamp": datetime.utcnow(), "username": session.get("username")})
            predictions_col.insert_one(doc)
        except Exception as e:
            print(f"??  Could not save prediction: {e}")
    return jsonify({"Fraud": int(pred), "Probability": float(prob)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
