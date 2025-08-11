import pandas as pd
import numpy as np
import re
import string
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, precision_score
from torch.utils.data import DataLoader, TensorDataset
from flask import Flask, request, render_template, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
from collections import defaultdict
from werkzeug.security import generate_password_hash, check_password_hash

# Initialize Flask app and database
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# User model for storing user data
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)

# Load dataset
data = pd.read_csv(r"C:\Users\Abc\Downloads\spam mail.csv", encoding='latin1')
data.rename(columns={'Category': 'label', 'Masseges': 'text'}, inplace=True)

# In-memory storage for daily stats
prediction_log = defaultdict(lambda: {'spam': 0, 'not_spam': 0})

def preprocess_data(data):
    data = data.dropna()
    data['label'] = data['label'].map({'spam': 1, 'ham': 0})

    def clean_text(text):
        text = text.lower()
        text = re.sub(f"[{string.punctuation}]", "", text)
        text = re.sub(r"\d+", "", text)
        return text

    data['text'] = data['text'].apply(clean_text)
    return data

data = preprocess_data(data)
X_train, X_test, y_train, y_test = train_test_split(
    data['text'], data['label'], test_size=0.2, random_state=42, stratify=data['label'])

vectorizer = CountVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train).toarray()
X_test_vec = vectorizer.transform(X_test).toarray()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_train_tensor = torch.tensor(X_train_vec, dtype=torch.float32).to(device)
X_test_tensor = torch.tensor(X_test_vec, dtype=torch.float32).to(device)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).to(device)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).to(device)

dataset = TensorDataset(X_train_tensor, y_train_tensor)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

class SpamClassifier(nn.Module):
    def __init__(self, input_size):
        super(SpamClassifier, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return self.sigmoid(x)

model = SpamClassifier(input_size=5000).to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):
    for inputs, labels in dataloader:
        optimizer.zero_grad()
        outputs = model(inputs).squeeze()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

def evaluate_model():
    with torch.no_grad():
        predictions = model(X_test_tensor).squeeze().cpu().numpy()
        predictions = (predictions > 0.5).astype(int)
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
    return round(accuracy * 100, 2), round(precision * 100, 2)

accuracy, precision = evaluate_model()

def predict_email(email_text):
    email_vec = vectorizer.transform([email_text]).toarray()
    email_tensor = torch.tensor(email_vec, dtype=torch.float32).to(device)
    prediction = model(email_tensor).item()
    return "Spam" if prediction > 0.5 else "Not Spam"

def get_chart_data():
    labels = sorted(prediction_log.keys())
    spam_percent = []
    not_spam_percent = []

    for date in labels:
        total = prediction_log[date]['spam'] + prediction_log[date]['not_spam']
        if total == 0:
            spam_percent.append(0)
            not_spam_percent.append(0)
        else:
            spam_percent.append(round((prediction_log[date]['spam'] / total) * 100, 2))
            not_spam_percent.append(round((prediction_log[date]['not_spam'] / total) * 100, 2))

    return labels, spam_percent, not_spam_percent

# Signup route
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')

        new_user = User(username=username, password=hashed_password)

        try:
            db.session.add(new_user)
            db.session.commit()
            flash('Signup successful, you can log in now!', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            flash('An error occurred. Please try again.', 'danger')
            return redirect(url_for('signup'))

    return render_template('signup.html')

# Login route
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash('Login successful!', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid credentials. Please try again.', 'danger')

    return render_template('login.html')

# Logout route
@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('username', None)
    flash('Logged out successfully!', 'success')
    return redirect(url_for('index'))

# Home route
@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    email_text = ""
    if request.method == 'POST':
        email_text = request.form['email_text']
        result = predict_email(email_text)

        # Log prediction
        today = datetime.now().strftime("%Y-%m-%d")
        if result == "Spam":
            prediction_log[today]['spam'] += 1
        else:
            prediction_log[today]['not_spam'] += 1

    labels, spam_percent, not_spam_percent = get_chart_data()

    return render_template(
        'index.html',
        result=result,
        email_text=email_text,
        accuracy=accuracy,
        precision=precision,
        labels=labels,
        spam_percent=spam_percent,
        not_spam_percent=not_spam_percent
    )


@app.route('/users')
def users():
    all_users = User.query.all()
    return render_template('users.html', users=all_users)


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)# Initialize Flask app and database