"""Flask application for AI-Based Smart Complaint Classifier."""
import os, pickle, re, io, base64
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file, flash, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

app = Flask(__name__)
app.secret_key = "complaint_classifier_secret"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///complaints.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# ── Models ────────────────────────────────────────────────────────────────────

class Complaint(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), nullable=False)
    complaint_text = db.Column(db.Text, nullable=False)
    category = db.Column(db.String(100))
    confidence = db.Column(db.Float)
    submitted_at = db.Column(db.DateTime, default=datetime.utcnow)

class AdminUser(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    last_login = db.Column(db.DateTime)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

# ── Auth helpers ─────────────────────────────────────────────────────────────

def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("admin_logged_in"):
            flash("Please log in to access the admin area.", "warning")
            return redirect(url_for("admin_login"))
        return f(*args, **kwargs)
    return decorated

# ── NLP helpers ───────────────────────────────────────────────────────────────

lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in _stop_words and len(t) > 2]
    return " ".join(tokens)

# ── Load ML model ─────────────────────────────────────────────────────────────

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

def load_model():
    clf_path = os.path.join(MODEL_DIR, "classifier.pkl")
    le_path = os.path.join(MODEL_DIR, "label_encoder.pkl")
    info_path = os.path.join(MODEL_DIR, "model_info.pkl")
    if not os.path.exists(clf_path):
        return None, None, None
    with open(clf_path, "rb") as f:
        clf = pickle.load(f)
    with open(le_path, "rb") as f:
        le = pickle.load(f)
    with open(info_path, "rb") as f:
        info = pickle.load(f)
    return clf, le, info

classifier, label_encoder, model_info = load_model()

def predict_category(text):
    if classifier is None:
        return "Model not trained", 0.0
    clean = preprocess(text)
    pred = classifier.predict([clean])[0]
    category = label_encoder.inverse_transform([pred])[0]
    # Confidence via decision function or predict_proba
    try:
        proba = classifier.predict_proba([clean])[0]
        confidence = float(np.max(proba))
    except AttributeError:
        confidence = 1.0
    return category, confidence

# ── Chart helpers ─────────────────────────────────────────────────────────────

COLORS = ["#4e73df", "#1cc88a", "#e74a3b", "#f6c23e", "#36b9cc", "#858796"]

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded

def category_pie_chart(data: dict):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(data.values(), labels=data.keys(), autopct="%1.1f%%",
           colors=COLORS[:len(data)], startangle=140)
    ax.set_title("Complaints by Category")
    return fig_to_base64(fig)

def category_bar_chart(data: dict):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(data.keys(), data.values(), color=COLORS[:len(data)])
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    ax.set_title("Complaint Volume by Category")
    plt.xticks(rotation=20, ha="right")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.tight_layout()
    return fig_to_base64(fig)

def trend_chart(complaints):
    if not complaints:
        return None
    df = pd.DataFrame([{"date": c.submitted_at.date(), "id": c.id} for c in complaints])
    trend = df.groupby("date")["id"].count()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(trend.index, trend.values, marker="o", color="#4e73df", linewidth=2)
    ax.fill_between(trend.index, trend.values, alpha=0.15, color="#4e73df")
    ax.set_xlabel("Date")
    ax.set_ylabel("Complaints")
    ax.set_title("Complaint Trend Over Time")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    return fig_to_base64(fig)

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    total = Complaint.query.count()
    recent = Complaint.query.order_by(Complaint.submitted_at.desc()).limit(5).all()
    return render_template("home.html", total=total, recent=recent)

@app.route("/submit", methods=["GET", "POST"])
def submit():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        text = request.form.get("complaint_text", "").strip()
        if not name or not email or not text:
            flash("All fields are required.", "danger")
            return redirect(url_for("submit"))
        category, confidence = predict_category(text)
        complaint = Complaint(name=name, email=email, complaint_text=text,
                              category=category, confidence=confidence)
        db.session.add(complaint)
        db.session.commit()
        return redirect(url_for("result", complaint_id=complaint.id))
    return render_template("submit.html")

@app.route("/result/<int:complaint_id>")
def result(complaint_id):
    complaint = Complaint.query.get_or_404(complaint_id)
    return render_template("result.html", complaint=complaint)

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if session.get("admin_logged_in"):
        return redirect(url_for("admin"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        admin = AdminUser.query.filter_by(username=username).first()
        if admin and admin.check_password(password):
            session["admin_logged_in"] = True
            session["admin_username"] = admin.username
            admin.last_login = datetime.utcnow()
            db.session.commit()
            flash(f"Welcome back, {admin.username}!", "success")
            return redirect(url_for("admin"))
        flash("Invalid username or password.", "danger")
    return render_template("login.html")

@app.route("/admin/logout")
def admin_logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("admin_login"))

@app.route("/admin")
@admin_required
def admin():
    search = request.args.get("search", "").strip()
    category_filter = request.args.get("category", "").strip()
    query = Complaint.query
    if search:
        query = query.filter(Complaint.complaint_text.ilike(f"%{search}%"))
    if category_filter:
        query = query.filter(Complaint.category == category_filter)
    complaints = query.order_by(Complaint.submitted_at.desc()).all()
    categories = db.session.query(Complaint.category).distinct().all()
    categories = [c[0] for c in categories if c[0]]
    return render_template("admin.html", complaints=complaints,
                           categories=categories, search=search,
                           selected_category=category_filter)

@app.route("/analytics")
@admin_required
def analytics():
    complaints = Complaint.query.all()
    cat_counts = {}
    for c in complaints:
        cat_counts[c.category] = cat_counts.get(c.category, 0) + 1

    pie = category_pie_chart(cat_counts) if cat_counts else None
    bar = category_bar_chart(cat_counts) if cat_counts else None
    trend = trend_chart(complaints)

    acc_chart = None
    accuracies = {}
    if model_info:
        accuracies = model_info.get("accuracies", {})
        if accuracies:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar(accuracies.keys(), accuracies.values(),
                   color=["#4e73df", "#1cc88a", "#e74a3b"])
            ax.set_ylim(0, 1.1)
            ax.set_ylabel("Accuracy")
            ax.set_title("Model Accuracy Comparison")
            for i, (k, v) in enumerate(accuracies.items()):
                ax.text(i, v + 0.02, f"{v:.2%}", ha="center")
            plt.tight_layout()
            acc_chart = fig_to_base64(fig)

    return render_template("analytics.html", pie=pie, bar=bar, trend=trend,
                           acc_chart=acc_chart, cat_counts=cat_counts,
                           accuracies=accuracies, model_info=model_info,
                           total=len(complaints))

@app.route("/api/classify", methods=["POST"])
def api_classify():
    data = request.get_json(force=True)
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "No text provided"}), 400
    category, confidence = predict_category(text)
    return jsonify({"category": category, "confidence": round(confidence, 4)})

@app.route("/download")
@admin_required
def download():
    complaints = Complaint.query.order_by(Complaint.submitted_at.desc()).all()
    rows = [{
        "ID": c.id, "Name": c.name, "Email": c.email,
        "Complaint": c.complaint_text, "Category": c.category,
        "Confidence": f"{c.confidence:.2%}" if c.confidence else "",
        "Submitted At": c.submitted_at.strftime("%Y-%m-%d %H:%M:%S"),
    } for c in complaints]
    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(buf, mimetype="text/csv", as_attachment=True,
                     download_name="complaints_report.csv")

@app.route("/admin/delete/<int:complaint_id>", methods=["POST"])
@admin_required
def delete_complaint(complaint_id):
    complaint = Complaint.query.get_or_404(complaint_id)
    db.session.delete(complaint)
    db.session.commit()
    flash("Complaint deleted.", "success")
    return redirect(url_for("admin"))

# ── Init ──────────────────────────────────────────────────────────────────────

with app.app_context():
    db.create_all()
    # Seed default admin if none exists
    if not AdminUser.query.first():
        default_admin = AdminUser(username="admin")
        default_admin.set_password("admin123")
        db.session.add(default_admin)
        db.session.commit()
        print("Default admin created → username: admin | password: admin123")

if __name__ == "__main__":
    app.run(debug=True)
