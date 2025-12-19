import os
import faiss
import pickle
import numpy as np
from PyPDF2 import PdfReader
import google.generativeai as genai
from tqdm import tqdm
from dotenv import load_dotenv

# Load .env
load_dotenv()

# Get Gemini API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("⚠️ Please set your GEMINI_API_KEY in the .env file.")
genai.configure(api_key=GEMINI_API_KEY)

# --- Step 1: Read PDF ---
PDF_PATH = "data.pdf"  # replace with your document name
reader = PdfReader(PDF_PATH)
text = ""
for page in reader.pages:
    text += page.extract_text() + " "

# --- Step 2: Split into chunks ---
def split_text(text, chunk_size=500):
    words = text.split()
    return [' '.join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

chunks = split_text(text)

# --- Step 3: Create embeddings ---
model = "models/text-embedding-004"
embeddings = []
for chunk in tqdm(chunks, desc="Generating embeddings"):
    response = genai.embed_content(model=model, content=chunk)
    embeddings.append(response["embedding"])

embeddings = np.array(embeddings).astype("float32")

# --- Step 4: Create FAISS index ---
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# --- Step 5: Save index and chunks ---
with open("index.pkl", "wb") as f:
    pickle.dump({"index": index, "chunks": chunks}, f)

print("✅ Index built and saved as index.pkl")
