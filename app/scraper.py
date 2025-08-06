# === File: app/scraper.py ===
import os
import re
import faiss
import hashlib
import requests
import pandas as pd
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader
from urllib.parse import urljoin, urlparse
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from tqdm import tqdm

from app.config import EXCEL_FILE_PATH, CSV_FILE_PATH
from app.embedder import get_embeddings
from app.vector_handler import load_index, save_index

model_meta_fields = ['source', 'url', 'hash', 'tags', 'region', 'framework']

def init_browser():
    options = Options()
    options.add_argument('--headless')
    options.add_argument('--disable-gpu')
    options.add_argument('--no-sandbox')
    service = Service()
    return webdriver.Chrome(service=service, options=options)

def extract_visible_text(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "header", "footer", "nav", "noscript"]):
        tag.decompose()
    return " ".join(soup.get_text(separator=" ", strip=True).split())

def extract_pdf_text(url):
    try:
        response = requests.get(url)
        with open("temp.pdf", "wb") as f:
            f.write(response.content)
        reader = PdfReader("temp.pdf")
        text = "\n".join([p.extract_text() for p in reader.pages if p.extract_text()])
        os.remove("temp.pdf")
        return text
    except:
        return ""

def extract_meta_tags(soup):
    meta = {}
    for m in soup.find_all("meta"):
        if m.get("name"):
            meta[m.get("name").lower()] = m.get("content", "")
        if m.get("property"):
            meta[m.get("property").lower()] = m.get("content", "")
    return meta

def get_all_links(soup, base):
    return list({urljoin(base, tag['href']) for tag in soup.find_all('a', href=True) if urlparse(urljoin(base, tag['href'])).netloc == urlparse(base).netloc})

def scrape_full_content(driver, url):
    try:
        driver.get(url)
        WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.TAG_NAME, "body")))
        soup = BeautifulSoup(driver.page_source, "html.parser")
        base_text = extract_visible_text(driver.page_source)
        pdf_links = [l for l in get_all_links(soup, url) if l.endswith(".pdf")]
        pdf_texts = [extract_pdf_text(l) for l in pdf_links]
        return base_text + "\n" + "\n".join(pdf_texts), extract_meta_tags(soup)
    except:
        return "", {}

def scrape_all_sites():
    index, metadata = load_index()
    df_existing = pd.read_csv(CSV_FILE_PATH) if os.path.exists(CSV_FILE_PATH) else pd.DataFrame(columns=model_meta_fields + ['text'])
    existing_hashes = set(df_existing['hash'].tolist())
    
    df_input = pd.read_excel(EXCEL_FILE_PATH)
    urls = df_input['URL'].dropna().unique().tolist()

    driver = init_browser()
    new_rows = []

    for url in tqdm(urls, desc="Scraping URLs"):
        if not isinstance(url, str) or not url.startswith("http"):
            continue
        text, meta = scrape_full_content(driver, url)
        if not text or len(text) < 100:
            continue
        title = meta.get("og:title") or meta.get("title") or url
        content_hash = hashlib.md5((title + text).encode()).hexdigest()
        if content_hash in existing_hashes:
            continue

        row = df_input[df_input['URL'] == url].iloc[0]
        new_rows.append({
            'source': row.get('Source', meta.get("og:site_name", url)),
            'url': url,
            'text': text,
            'hash': content_hash,
            'tags': row.get('Tags', ''),
            'region': row.get('Region', ''),
            'framework': row.get('Framework Type', '')
        })

    driver.quit()

    if new_rows:
        df_new = pd.DataFrame(new_rows)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        df_combined.to_csv(CSV_FILE_PATH, index=False)

        embeddings = get_embeddings(df_new['text'].tolist())
        import numpy as np
        if index is None:
            index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(np.array(embeddings).astype("float32"))
        metadata.extend(df_new[model_meta_fields].to_dict(orient='records'))
        save_index(index, metadata)

    return index, metadata