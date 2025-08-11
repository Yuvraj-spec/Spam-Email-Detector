Spam Email Classification Web Application Using Machine Learning

📄 Project Description:
This project is a machine learning-powered web application designed to detect and classify spam emails with high accuracy. It combines the power of Natural Language Processing (NLP) and deep learning to analyze the content of an email and predict whether it is spam (unwanted/junk) or ham (legitimate). The system is developed using Python for backend logic, Flask as the web framework, and a trained PyTorch neural network model for prediction.

The application accepts user input in the form of raw email text through a simple web interface. It processes the input using text preprocessing techniques, transforms it into a numerical vector using CountVectorizer, and passes it through a trained deep learning model that returns a binary label:

1 – Spam

0 – Not Spam

The system also includes user authentication features such as sign-up and login, storing user credentials securely in an SQLite database with hashed passwords.

This project demonstrates full-stack development, combining machine learning with web development, user authentication, and database integration.

🔧 Key Functionalities:
User Registration and Login
Allows users to create accounts and securely log in to access the spam detection feature.

Spam Prediction Module
Accepts user input (email text), preprocesses it, vectorizes the text, and makes predictions using a trained PyTorch model.

Database Integration
User credentials are stored in a SQLite database using SQLAlchemy ORM with hashed passwords for security.

Model Training (Offline)
A deep learning model was trained on a spam/ham dataset using PyTorch. The model was saved and used for inference during runtime.

Simple and Clean User Interface
Built using HTML and CSS to allow easy input and display results clearly.

🛠 Technologies & Tools Used:
1. Languages:
Python 3.12 – Backend programming and model logic.

HTML, CSS – Frontend design for UI layout and styling.

2. Framework:
Flask – Python-based micro-framework used for routing, backend logic, and serving the web app locally.

3. Libraries & Modules:
a. Machine Learning & NLP:
PyTorch – For building, training, and loading the neural network model.

Scikit-learn – Includes:

CountVectorizer – Converts text to numeric vectors using Bag of Words.

train_test_split – For splitting training/testing datasets.

metrics – For model evaluation like accuracy or confusion matrix.

b. Text Preprocessing:
re (Regular Expressions) – Cleans text by removing links, special characters, and punctuation.

string / nltk (optional) – To remove stopwords and tokenize text.

c. Data Handling:
pandas – For dataset loading and manipulation.

4. Database:
SQLite – Lightweight local database used for storing user login information.

SQLAlchemy ORM – Python-based ORM for interacting with the SQLite database using models (e.g., User class).

5. Frontend:
HTML & CSS – To design and render forms for email input, login/signup, and display of prediction results.

6. Development Platform:
Visual Studio Code (VS Code) – IDE used for code development.

Browser (e.g., Chrome) – To run and test the web interface at http://127.0.0.1:5000.

🧪 Testing:
Unit Testing – For validating model components like preprocessing, vectorization, and predictions.

Manual Testing – For validating user registration, login flow, and spam prediction via the web interface.

🔒 Security Measures:
Passwords are hashed before storage.

User input is validated to prevent injection or crashes.
