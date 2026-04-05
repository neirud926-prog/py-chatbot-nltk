# NLTK LancasterStemmer + Keras Neural Network

import nltk
from nltk.stem.lancaster import LancasterStemmer
stemmer = LancasterStemmer()
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

import numpy as np
import random
import json
import os
from datetime import datetime
from tensorflow.keras import layers, models
import pickle


# EXTERNAL FILE PATHS (data stored outside code)

USER_FILE     = "User.jsonl"
QUIZ_FILE     = "Py_QuizQuestion.jsonl"
USERDATA_FILE = "UserData.jsonl"
INTENTS_FILE  = "intents.json"


# USER DATA HELPERS

def load_users():
    """Load username/password pairs from User.jsonl."""
    users = {}
    with open(USER_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                u = json.loads(line)
                users[u["Username"]] = u["Password"]
    return users


def load_user_data():
    """Load per-user session data (login count, scores, chat history)."""
    data = {}
    if os.path.exists(USERDATA_FILE):
        with open(USERDATA_FILE) as f:
            for line in f:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    data[record["Username"]] = record
    return data


def save_user_data(data):
    """Persist all user session data back to UserData.jsonl."""
    with open(USERDATA_FILE, "w") as f:
        for record in data.values():
            f.write(json.dumps(record) + "\n")


def get_or_create_record(username, user_data):
    """Return existing record or create a fresh one for a user."""
    if username not in user_data:
        user_data[username] = {
            "Username":      username,
            "LoginCount":    0,
            "QuizScores":    [],
            "LastChatTopic": "",
            "LastLogin":     ""
        }
    return user_data[username]

# ============================================================
# LOGIN
# ============================================================

def login():
    """Authenticate user; track login count and timestamp."""
    print("\n" + "=" * 55)
    print("  PolyU SPEED SEHS4678 - Python Learning Chatbot")
    print("  Member: WFW")
    print("=" * 55)

    users     = load_users()
    user_data = load_user_data()

    for attempt in range(3):
        username = input("\nUsername: ").strip()
        password = input("Password: ").strip()

        if username in users and users[username] == password:
            record = get_or_create_record(username, user_data)
            record["LoginCount"] += 1
            record["LastLogin"]   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            save_user_data(user_data)

            count = record["LoginCount"]
            if count == 1:
                print(f"\nWelcome, {username}! Great to have you here!")
            else:
                print(f"\nWelcome back, {username}! This is your visit #{count}.")
            return username, record, user_data

        remaining = 2 - attempt
        if remaining > 0:
            print(f"  Invalid credentials. {remaining} attempt(s) remaining.")
        else:
            print("  Too many failed attempts. Goodbye!")
            exit(0)

    return None, None, None


# QUIZ ME


def load_quiz_questions():
    """Load MC questions from Py_QuizQuestion.jsonl."""
    questions = []
    with open(QUIZ_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def run_quiz(record, user_data):
    """Run the full MC quiz; save results to UserData.jsonl."""
    questions = load_quiz_questions()
    # Preserve topic order, deduplicate
    topics = list(dict.fromkeys(q["Topic"] for q in questions))

    print("\n" + "=" * 55)
    print("  QUIZ ME  —  Topics: " + ", ".join(topics))
    print("=" * 55)

    total_score = 0
    total_qs    = 0
    opt_keys    = ["OptionA", "OptionB", "OptionC", "OptionD", "OptionE"]
    opt_labels  = ["A",       "B",       "C",       "D",       "E"      ]

    for topic in topics:
        topic_qs = [q for q in questions if q["Topic"] == topic]
        print(f"\n-- Topic: {topic} --")

        for i, q in enumerate(topic_qs, 1):
            print(f"\nQ{i}. {q['Question']}")
            for key, label in zip(opt_keys, opt_labels):
                if key in q:
                    print(f"   {label}) {q[key]}")

            while True:
                answer = input("Your answer (A/B/C/D/E): ").strip().upper()
                if answer in opt_labels:
                    break
                print("  Please enter A, B, C, D, or E.")

            correct_key   = q["CorrectAnswer"]          # e.g. "OptionA"
            correct_label = correct_key.replace("Option", "")   # "A"

            if answer == correct_label:
                print("  Correct! Well done!")
                total_score += 1
            else:
                print(f"  Not quite! Correct answer: {correct_label}) {q[correct_key]}")
                print("  Every mistake is a learning opportunity — keep going!")

            total_questions_so_far = total_qs + i
            # Inline encouragement during quiz
            if total_questions_so_far % 4 == 0:
                print("  [ You're doing great — keep it up! ]")

            total_qs += 1

    pct = total_score / total_qs * 100
    print(f"\n{'='*55}")
    print(f"  Quiz complete! Score: {total_score}/{total_qs}  ({pct:.0f}%)")
    if pct == 100:
        print("  Outstanding — perfect score!")
    elif pct >= 70:
        print("  Great work! You have a solid understanding.")
    elif pct >= 50:
        print("  Good effort! A bit more practice and you'll ace it.")
    else:
        print("  Don't worry — review the topics and try again!")
    print("=" * 55)

    record["QuizScores"].append({
        "Score": total_score,
        "Total": total_qs,
        "Date":  datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    save_user_data(user_data)
    return total_score, total_qs

# ============================================================
# ENCOURAGE ME
# ============================================================

def encourage_me(record):
    """Print personalised encouragement based on quiz results,
    login frequency, and last chat topic."""
    username    = record["Username"]
    login_count = record["LoginCount"]
    scores      = record["QuizScores"]
    last_topic  = record.get("LastChatTopic", "")

    print("\n" + "=" * 55)
    print("  ENCOURAGE ME")
    print("=" * 55)

    # Base greeting
    msg = f"Hi {username}! "

    # Login frequency encouragement
    if login_count >= 10:
        msg += f"Wow — {login_count} logins! Your dedication is truly impressive. "
    elif login_count >= 5:
        msg += f"You've visited {login_count} times — consistency is the key to mastery! "
    else:
        msg += f"This is visit #{login_count}. "

    # Quiz-based encouragement
    if not scores:
        msg += "You haven't taken the quiz yet — why not give it a try?"
    else:
        latest  = scores[-1]
        score   = latest["Score"]
        total   = latest["Total"]
        pct     = score / total * 100
        all_avg = sum(s["Score"] / s["Total"] * 100 for s in scores) / len(scores)

        if pct == 100:
            msg += f"Perfect score last time ({score}/{total})! You're a Python star! "
        elif pct >= 70:
            msg += (f"Your last quiz score was {score}/{total} ({pct:.0f}%) — "
                    f"solid work! Keep building on that. ")
        elif pct >= 50:
            msg += (f"You scored {score}/{total} ({pct:.0f}%) last time. "
                    f"You're improving — keep practising! ")
        else:
            msg += (f"You scored {score}/{total} ({pct:.0f}%) last time. "
                    f"Every expert was once a beginner — don't give up! ")

        if len(scores) > 1:
            msg += f"Your average across {len(scores)} attempts is {all_avg:.0f}%. "

    # Chat-topic-based encouragement
    if last_topic and last_topic not in ("greeting", "goodbye", "off_topic"):
        msg += f"I noticed you were exploring '{last_topic}' — that's a great topic! "

    # Motivational sign-off
    closings = [
        "You can do it!",
        "Keep up the amazing work!",
        "Believe in yourself — Python is learnable!",
        "Every line of code you write makes you better.",
        "Rome wasn't built in a day, and neither is Python expertise!"
    ]
    msg += random.choice(closings)

    print("\n" + msg)
    print("=" * 55)

# ============================================================
# CHAT WITH ME  — NLTK + Keras neural network
# ============================================================

def read_intent(intents_file):
    """Parse intents.json into word/label/training data."""
    with open(intents_file, encoding='utf-8') as f:
        data = json.load(f)

    words  = []
    labels = []
    docs_x = []
    docs_y = []

    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            wrds = nltk.word_tokenize(pattern)
            words.extend(wrds)
            docs_x.append(wrds)
            docs_y.append(intent["tag"])
        if intent["tag"] not in labels:
            labels.append(intent["tag"])

    words  = sorted(list(set(stemmer.stem(w.lower()) for w in words if w != "?")))
    labels = sorted(labels)
    return labels, words, docs_x, docs_y, data


def make_BOW(labels, words, docs_x, docs_y):
    """Convert tokenised patterns to Bag-of-Words training arrays."""
    training = []
    output   = []
    empty    = [0] * len(labels)

    for x, doc in enumerate(docs_x):
        stemmed = [stemmer.stem(w.lower()) for w in doc]
        bag = [1 if w in stemmed else 0 for w in words]
        row = empty[:]
        row[labels.index(docs_y[x])] = 1
        training.append(bag)
        output.append(row)

    return np.array(training), np.array(output)


def bag_of_words(s, words):
    """Convert a user sentence to a BOW vector."""
    stemmed = [stemmer.stem(w.lower()) for w in nltk.word_tokenize(s)]
    return np.array([1 if w in stemmed else 0 for w in words])


def build_and_train_model(training, output):
    """Build and train the Keras classification model."""
    model = models.Sequential([
        layers.Input(shape=(len(training[0]),)),
        layers.Dense(8, activation='relu'),
        layers.Dense(8, activation='relu'),
        layers.Dense(len(output[0]), activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    model.fit(training, output, epochs=500, batch_size=8, verbose=0)
    return model


def chat_with_me(record, user_data, model, labels, words, data):
    """Interactive chat loop; topics restricted to Python / programming."""
    print("\n" + "=" * 55)
    print("  CHAT WITH ME  —  Python & Programming Topics")
    print("  (type 'done' to return to the main menu)")
    print("=" * 55 + "\n")

    CONFIDENCE_THRESHOLD = 0.45
    BLOCKED_TAGS         = {"off_topic"}

    while True:
        inp = input("You: ").strip()
        if not inp:
            continue
        if inp.lower() in ("done", "quit", "exit", "back"):
            print("Bot: Happy coding! Returning to the main menu.\n")
            break

        vec     = bag_of_words(inp, words).reshape(1, -1)
        results = model.predict(vec, verbose=0)
        idx     = np.argmax(results)
        conf    = results[0][idx]
        tag     = labels[idx]

        if conf < CONFIDENCE_THRESHOLD or tag in BLOCKED_TAGS:
            print("Bot: I'm here to help with Python and programming topics. "
                  "Try asking about sets, dictionaries, lambda, OOP, or general Python!\n")
            continue

        for intent in data["intents"]:
            if intent["tag"] == tag:
                print(f"Bot: {random.choice(intent['responses'])}\n")
                record["LastChatTopic"] = intent.get("topic", tag)
                save_user_data(user_data)
                break


# MAIN ENTRY POINT

MODEL_FILE = "chatbot_model.keras"
VOCAB_FILE  = "chatbot_vocab.pkl"

def main():
    labels, words, docs_x, docs_y, data = read_intent(INTENTS_FILE)

    if os.path.exists(MODEL_FILE) and os.path.exists(VOCAB_FILE):
        print("\nLoading saved model...")
        from tensorflow.keras.models import load_model
        model = load_model(MODEL_FILE)
        with open(VOCAB_FILE, "rb") as f:
            labels, words = pickle.load(f)
    else:
        print("\nInitialising chatbot (training model)...")
        training, output = make_BOW(labels, words, docs_x, docs_y)
        model            = build_and_train_model(training, output)
        model.save(MODEL_FILE)
        with open(VOCAB_FILE, "wb") as f:
            pickle.dump((labels, words), f)

    print("Chatbot is ready!\n")

    username, record, user_data = login()
    if not username:
        return

    menu = {
        "1": ("Quiz me",       lambda: run_quiz(record, user_data)),
        "2": ("Encourage me",  lambda: encourage_me(record)),
        "3": ("Chat with me",  lambda: chat_with_me(record, user_data,
                                                     model, labels, words, data)),
        "4": ("Quit",          None)
    }

    while True:
        print("\n" + "-" * 40)
        print("  Main Menu")
        for key, (name, _) in menu.items():
            print(f"  {key}. {name}")
        print("-" * 40)

        choice = input("Choice (1/2/3/4): ").strip()

        if choice == "4":
            print(f"\nGoodbye, {username}! Keep learning Python!")
            break
        elif choice in menu:
            menu[choice][1]()
        else:
            print("  Please enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()