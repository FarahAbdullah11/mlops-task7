
import chromadb  # type: ignore
from chromadb.utils import embedding_functions  # type: ignore
from pathlib import Path

# 1. Get the project folder path
BASE_DIR = Path(__file__).resolve().parent.parent

# 2. Setup ChromaDB (Persistent saves to disk)
DB_PATH = BASE_DIR / "db_simple"
client = chromadb.PersistentClient(path=str(DB_PATH))

# 3. Default Embedding Function (Sentence Transformers)
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# 4. Create Collection (The "Table")
collection = client.get_or_create_collection(
    name="policy",
    embedding_function=ef
)

# 5. Read and Chunk Data
DOC_PATH = BASE_DIR / "docs" / "company_policy.txt"

with open(DOC_PATH, "r", encoding="utf-8") as f:
    # Split by lines to create separate facts
    documents = [
        line.strip()
        for line in f.read().splitlines()
        if line.strip()
    ]

# 6. Generate IDs
ids = [f"id_{i}" for i in range(len(documents))]

# 7. Add to Database (Vectors are created automatically!)
if documents:
    collection.add(
        documents=documents,
        ids=ids
    )

print("Simple ingestion complete!")
print(f"Total documents added: {len(documents)}")
print(f"Database location: {DB_PATH}")
