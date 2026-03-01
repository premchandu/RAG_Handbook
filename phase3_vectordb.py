# phase3_vectordb.py

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Document is LangChain's wrapper for a piece of text.
# page_content = the actual text
# metadata = any extra info you want to attach (source, page number, date, etc.)
# metadata is NOT embedded — it's just stored alongside for reference
documents = [
    Document(
        page_content="Employees get 20 days of paid leave per year. Leave resets every January.",
        metadata={"source": "hr_policy.pdf", "page": 1}
    ),
    Document(
        page_content="Remote work is allowed up to 3 days per week. Core hours are 10am-3pm.",
        metadata={"source": "hr_policy.pdf", "page": 2}
    ),
    Document(
        page_content="Health insurance covers employee and immediate family. Dental is optional.",
        metadata={"source": "hr_policy.pdf", "page": 3}
    ),
    Document(
        page_content="Annual performance reviews happen in December. Bonuses are paid in January.",
        metadata={"source": "hr_policy.pdf", "page": 4}
    ),
    Document(
        page_content="Python and TypeScript are the approved languages for backend services.",
        metadata={"source": "engineering_guidelines.pdf", "page": 1}
    ),
]

# Chroma.from_documents() does THREE things in one call:
# 1. Takes each Document's page_content
# 2. Runs it through the embeddings model to get vectors
# 3. Stores both the vector AND the original text in a local ChromaDB instance
#
# persist_directory= means it saves to disk, not just in memory.
# Next time you run, you can load from disk instead of re-embedding.
# collection_name= is like a table name in a relational DB.
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="company_docs"
)

print("✅ Documents embedded and stored in ChromaDB")
print(f"Total documents stored: {vectorstore._collection.count()}")

# Now let's query it — this is the magic moment
query = "How many vacation days do I get?"

# .similarity_search() does this:
# 1. Embeds your query string into a vector
# 2. Computes cosine similarity between query vector and ALL stored vectors
# 3. Returns top k most similar documents
results = vectorstore.similarity_search(query, k=2)

print(f"\nQuery: '{query}'")
print(f"Top {len(results)} results:\n")

for i, doc in enumerate(results):
    print(f"Result {i+1}:")
    print(f"  Content : {doc.page_content}")
    print(f"  Source  : {doc.metadata['source']}, page {doc.metadata['page']}")
    print()