import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXCEL_FILE_PATH = os.path.join("data", "input_files", "Curated List of websites.xlsx")
CSV_FILE_PATH = os.path.join("data", "output_excel", "scraped_data.csv")
VECTOR_DIR = os.path.join("data", "vector_db")
INDEX_PATH = os.path.join(VECTOR_DIR, "index.faiss")
META_PATH = os.path.join(VECTOR_DIR, "meta.pkl")
MODEL_NAME = "all-MiniLM-L6-v2"
