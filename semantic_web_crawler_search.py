import math
import requests
from bs4 import BeautifulSoup

def clean_text(text: str) -> list:
    #Removes punctuation, converts to lowercase, and filters out stop words

    stop_words = ["i", "me", "my", "is", "am", "are", "a", "an", "the", "in", "on", "and", "for", "to", "of"]
    cleaned_string = "".join(char for char in text if char.isalnum() or char.isspace())
    cleaned_list = [word for word in cleaned_string.lower().split() if word not in stop_words]
    return cleaned_list

def build_vocabulary(corpus: list) -> list:
    #Scans the entire database to create the global n-dimensional vector space

    unique_words = set()
    for document in corpus:
        word_list = clean_text(document)
        unique_words.update(word_list)
    return list(unique_words)

def calculate_cosine_similarity(vec_a: list, vec_b: list) -> float:
    #Calculates the mathematical angle between two vectors to determine similarity

    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    
    if mag_a == 0 or mag_b == 0:
        return 0.0
        
    return dot_product / (mag_a * mag_b)

def vectorize_document(text: str, vocab: list) -> list:
    #Converts a string into a mathematical array based on the global vocabulary

    word_list = clean_text(text)
    vector = []
    for word in vocab:
        vector.append(word_list.count(word))
    return vector

def semantic_search(query: str, corpus: list) -> list:
    #The master pipeline: builds index, vectorizes query and corpus, and ranks results

    vocab = build_vocabulary(corpus)
    query_vector = vectorize_document(query, vocab)
    results = []
    
    for document in corpus:
        doc_vector = vectorize_document(document, vocab)
        score = calculate_cosine_similarity(query_vector, doc_vector)
        results.append([score, document])

    # Sort in descending order based on the similarity score
    sorted_results = sorted(results, key=lambda result: result[0], reverse=True)
    return sorted_results

def fetch_html(url: str):
    #Fetches the raw HTML content from a given URL.

    response = requests.get(url)
    if response.status_code == 200:
        return response.text
    else:
        return ""

def parse_quotes(html_content: str):
    #Parses the raw HTML and extracts quote text using BeautifulSoup.

    soup = BeautifulSoup(html_content, 'html.parser')
    quotes_list = []
    quote_tags = soup.find_all("span", class_="text")
    for quote_tag in quote_tags:
        quotes_list.append(quote_tag.text)
    return quotes_list

def scrape_all_quotes(max_pages: int):
    #Crawls multiple pages and aggregates all scraped quotes.

    master_quotes_list = []
    for page in range(1, max_pages + 1):
        url = f"http://quotes.toscrape.com/page/{page}/"
        print(f"Scraping page {page}...")
        html_content = fetch_html(url)
        if html_content:
            quotes = parse_quotes(html_content)
            master_quotes_list.extend(quotes)
    return master_quotes_list

#EXECUTION
if __name__ == "__main__":
    print("Initializing Web Scraper...")
    
    # 1. Scrape 5 pages (50 quotes) to build our database dynamically
    database = scrape_all_quotes(max_pages=5)
    
    print(f"\nSuccessfully scraped {len(database)} quotes!")
    
    # 2. Define a semantic concept to search for
    # Notice this sentence doesn't exactly match any specific quote!
    search_query = "thinking about the universe and reality"
    
    print(f"\nSEARCHING FOR: '{search_query}'\n")
    ranked_results = semantic_search(search_query, database)

    # 3. Print the Top 5 most relevant quotes based on Cosine Similarity
    print("--- TOP 5 MATCHES ---")
    for rank in ranked_results[:5]:
        print(f"Score: {rank[0]:.4f} | Quote: {rank[1]}")