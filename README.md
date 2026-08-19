# 📄 Document Classifier

A simple project that teaches a computer to read a short piece of text
and guess which category it belongs to: **Business, Sports, Technology,
or Health**.

---

## 🧸 First, the simple idea (like sorting toys)

Imagine you have a big box of toys. Some are **red circles**, some are
**blue squares**, some are **yellow triangles**. If someone shows you
a new toy, you can guess its group just by looking at its **shape**
and **color** — because you've seen many examples before.

That is exactly what this project does, except instead of toys, we
use **documents** (pieces of text), and instead of shape and color,
the computer looks at **which words appear** in the text.

- A document with words like "team", "match", "score" → probably **Sports**
- A document with words like "profit", "stock", "company" → probably **Business**
- A document with words like "app", "software", "device" → probably **Technology**
- A document with words like "doctor", "health", "patient" → probably **Health**

We show the computer many examples (this is called **training**), and
then it can guess the category of a brand new document it has never
seen before.

---

## 🗂️ What's in this project

```
document-classifier/
├── data/
│   └── sample_documents.csv     # example documents + their correct category
├── model/
│   ├── classifier.pkl           # the trained "brain" of the model
│   └── vectorizer.pkl           # turns words into numbers
├── train_model.py                # trains the model on the data
├── predict.py                    # test the model from the command line
├── app.py                        # the website (Streamlit) for live demo
├── requirements.txt              # list of libraries needed
└── README.md                     # this file
```

---

## 🐢 Step-by-step guide (very slow, one step at a time)

### Step 1 — Get the project onto your computer
If you downloaded this as a folder, just keep it as it is. If it's on
GitHub, click the green **Code** button, then **Download ZIP**, and
unzip it.

### Step 2 — Open a terminal in this folder
On Windows: open the folder, click the address bar, type `cmd`, press Enter.
On Mac: right-click the folder → "New Terminal at Folder".

### Step 3 — Install the required libraries
Type this and press Enter:
```
pip install -r requirements.txt
```
This installs the tools the project needs (pandas, scikit-learn, streamlit).

### Step 4 — Train the model
Type this and press Enter:
```
python train_model.py
```
You will see it print an accuracy score — this tells you how well the
computer learned. It also saves the trained "brain" inside the `model/`
folder.

### Step 5 — Test it from the command line (optional but fun)
```
python predict.py "The team scored a last minute goal to win the game."
```
It should print `Sports`.

### Step 6 — Run the live website on your computer
```
streamlit run app.py
```
A browser tab will open automatically at `http://localhost:8501`.
Type any sentence and click **Classify**.

---

## ☁️ Step 7 — Put it on GitHub (so you can submit the GitHub link)

1. Go to [github.com](https://github.com) and log in (or make a free account).
2. Click the **+** icon in the top right → **New repository**.
3. Name it something like `document-classifier`, keep it **Public**, click **Create repository**.
4. On the new empty repo page, follow the "…or push an existing repository" instructions, or simply click **uploading an existing file** and drag this whole folder's files in.
5. Commit / upload — now you have a GitHub link, e.g.
   `https://github.com/your-username/document-classifier`

---

## 🌍 Step 8 — Get a live link (free hosting with Streamlit Community Cloud)

1. Make sure your project is already pushed to GitHub (Step 7).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
3. Click **New app**.
4. Choose your `document-classifier` repository, branch `main`, and set the main file to `app.py`.
5. Click **Deploy**. Wait a minute or two while it installs everything.
6. You'll get a live public link like:
   `https://your-app-name.streamlit.app`

That link is your **Live link**, and your GitHub repo link is your
**GitHub link** — you can submit both.

---

## 📊 About the model

- **Data**: `data/sample_documents.csv` — 100+ short example documents,
  labeled by category.
- **Technique**: TF-IDF (turns words into meaningful numbers) +
  Multinomial Naive Bayes (a simple, well known text classification algorithm).
- **Accuracy**: around 90% on documents the model has never seen,
  when last trained.

You can freely add more rows to `data/sample_documents.csv` (more
examples, or even new categories) and simply run `train_model.py`
again — the model will relearn from the updated data.

## ✍️ A note on this project

This project was put together with AI assistance to help explain each
step and generate the starter code. Before submitting, make sure you've
actually run each step yourself, understand what the code does, and
check whether your course or instructor has any policy on using AI
help for assignments.
