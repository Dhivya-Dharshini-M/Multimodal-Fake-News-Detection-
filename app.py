from flask import Flask, render_template, request, redirect, session
from pymongo import MongoClient
from bson.objectid import ObjectId
from datetime import datetime
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification

# ===============================
# APP CONFIG
# ===============================
app = Flask(__name__)
app.secret_key = "secretkey"

# ===============================
# MONGODB
# ===============================
client = MongoClient("mongodb://localhost:27017/")
db = client["fake_news_db"]
users = db["users"]
posts = db["posts"]

# ===============================
# LOAD TRAINED BERT MODEL
# ===============================
MODEL_PATH = "model/bert_fake_news"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()

# ===============================
# BERT DETECTION FUNCTION
# ===============================
def detect_fake_news(text):
    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits
        probabilities = F.softmax(logits, dim=1)

        prediction = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][prediction].item()

    print("Prediction value:", prediction)
    print("Confidence:", confidence)

    # LABEL MAPPING
    # 0 = REAL
    # 1 = FAKE

    if prediction == 1:
        return True, [
            f"Predicted as FAKE",
            f"Model Confidence: {confidence*100:.2f}%"
        ]
    else:
        return False, [
            f"Predicted as REAL",
            f"Model Confidence: {confidence*100:.2f}%"
        ]

# ===============================
# ROUTES
# ===============================

@app.route("/")
def home():
    return redirect("/login")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        users.insert_one({
            "username": request.form["username"],
            "password": request.form["password"]
        })
        return redirect("/login")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = users.find_one({
            "username": request.form["username"],
            "password": request.form["password"]
        })
        if user:
            session["user"] = user["username"]
            return redirect("/dashboard")
    return render_template("login.html")

@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if "user" not in session:
        return redirect("/login")

    if request.method == "POST":
        content = request.form["content"]
        is_fake, reasons = detect_fake_news(content)

        posts.insert_one({
            "content": content,
            "username": session["user"],
            "parent_post": None,
            "root_user": session["user"],
            "is_fake": is_fake,
            "reasons": reasons,
            "created_at": datetime.now()
        })

    all_posts = list(posts.find().sort("_id", -1))
    return render_template("dashboard.html", posts=all_posts)

@app.route("/reshare/<post_id>")
def reshare(post_id):
    if "user" not in session:
        return redirect("/login")

    original = posts.find_one({"_id": ObjectId(post_id)})

    posts.insert_one({
        "content": original["content"],
        "username": session["user"],
        "parent_post": original["_id"],
        "root_user": original["root_user"],
        "is_fake": original["is_fake"],
        "reasons": original.get("reasons", []),
        "created_at": datetime.now()
    })

    return redirect("/dashboard")

@app.route("/analyze")
def analyze():
    if "user" not in session:
        return redirect("/login")

    fake_posts = list(posts.find({"is_fake": True}).sort("_id", -1))
    return render_template("analyze.html", posts=fake_posts)

@app.route("/chain/<post_id>")
def chain(post_id):
    chain_users = []
    timeline = []

    current = posts.find_one({"_id": ObjectId(post_id)})
    reasons = current.get("reasons", [])

    temp = current
    while temp:
        chain_users.append(temp["username"])
        timeline.append({
            "user": temp["username"],
            "time": temp.get("created_at")
        })

        if temp.get("parent_post"):
            temp = posts.find_one({"_id": temp["parent_post"]})
        else:
            break

    chain_users.reverse()
    timeline.reverse()

    return render_template(
        "chain.html",
        chain=chain_users,
        reasons=reasons,
        timeline=timeline
    )

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

# ===============================
# RUN
# ===============================
if __name__ == "__main__":
    app.run(debug=True)