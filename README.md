# 🕷️ AI Semantic Search Engine & Web Crawler

A from-scratch Natural Language Processing (NLP) search engine built entirely in pure Python.

Unlike standard keyword-based search engines, this project uses **Cosine Similarity** and a custom **Vector Space Model** to understand the meaning of a query, rather than just matching exact words. It includes an integrated web crawler to dynamically build its own searchable database from the web.

## 🚀 Features
* **Zero ML Libraries:** The core AI math (Vectorization, Dot Products, Euclidean Magnitudes) is built from scratch using pure Python, without relying on heavy frameworks like Scikit-Learn or Numpy.
* **Semantic Vector Space:** Automatically scans the database to build a global vocabulary and projects documents into an n-dimensional space.
* **NLP Preprocessing:** Custom text cleaning pipeline that strips punctuation, standardizes casing, and removes meaningless stop words to prevent false positive matches.
* **Autonomous Web Crawler:** Uses `requests` and `BeautifulSoup4` to paginate through target websites, scrape raw HTML, extract text, and dynamically inject it into the search corpus.

## 🛠️ Tech Stack
* **Language:** Python
* **Networking:** `requests
* **HTML Parsing:** `beautifulsoup4`
* **Math:**  Standard Python `math` module

## 💻 How to Run Locally

1. Clone the repository:
   ```bash
   git clone [https://github.com/Vinetix/Semantic-Search-Engine.git](https://github.com/Vinetix/Semantic-Search-Engine.git)

2. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`

3. Install the required dependencies::
   ```bash
   pip install requests beautifulsoup4

4. Run the main script from your terminal:
   ```bash
   python semantic_web_crawler_search.py

## 📊 How it works under the hood

* The script initializes the web scraper and navigates to `quotes.toscrape.com`.
* It crawls through multiple pages, extracting quote text and flattening it into a Python list.
* The corpus is passed to the NLP preprocessor to build the Global Vocabulary.
* A test query is mathematically compared against every scraped quote by calculating the angles between their vectors.
* The top 5 most semantically relevant quotes are returned to the user, ranked by their Cosine Similarity score (0.0 to 1.0).
