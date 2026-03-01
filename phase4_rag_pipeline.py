# phase4_rag_pipeline.py

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ── Step 1: Initialize LLM ──────────────────────────────────────────────────
# temperature controls randomness.
# 0 = deterministic/factual (what you want for RAG)
# 1 = more creative/random
llm = OllamaLLM(model="llama3.2", temperature=0)

# ── Step 2: Initialize Embeddings ───────────────────────────────────────────
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# ── Step 3: Load existing vector store from disk ────────────────────────────
# We already stored documents in Phase 3. Load them — no re-embedding needed.
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
    collection_name="company_docs"
)

# ── Step 4: Create a Retriever ──────────────────────────────────────────────
# A Retriever is just an abstraction over "search this vectorstore"
# search_kwargs={"k": 3} means "return the top 3 most relevant chunks"
# You can swap this retriever for any other source (web search, SQL, etc.)
# and the rest of the pipeline doesn't change. That's the power of abstraction.
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ── Step 5: Define the Prompt Template ─────────────────────────────────────
# This is the instruction wrapper we put around every user question.
# {context} will be replaced with retrieved documents at runtime.
# {question} will be replaced with the user's question at runtime.
#
# Notice the explicit instruction: "only use the context below"
# This GROUNDS the LLM — stops it from hallucinating from training data.
prompt_template = """You are a helpful assistant for company employees.
Answer the question using ONLY the information provided in the context below.
If the answer is not in the context, say "I don't have that information in the documents."

Context:
{context}

Question: {question}

Answer:"""

# PromptTemplate formalizes the template above.
# input_variables tells LangChain which placeholders to expect at runtime.
prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# ── Step 6: Helper to format retrieved docs ─────────────────────────────────
# retriever.invoke() returns a list of Document objects.
# The LLM expects a single string, not a list.
# This function joins all retrieved chunks into one block of text.
def format_docs(docs):
    return "\n\n---\n\n".join([
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in docs
    ])

# ── Step 7: Build the Chain using LCEL ─────────────────────────────────────
# LCEL (LangChain Expression Language) uses | to pipe data left to right.
# Think of it exactly like Unix pipes.
#
# This chain does the following for every .invoke() call:
#
# {"context": retriever | format_docs, "question": RunnablePassthrough()}
#   → Takes the input question
#   → Passes it to retriever → gets docs → format_docs turns them into string
#   → Also passes the original question through unchanged (RunnablePassthrough)
#   → Now we have a dict: {"context": "..retrieved text..", "question": "..user q.."}
#
# | prompt
#   → Injects context and question into the PromptTemplate
#   → Produces the final filled-in prompt string
#
# | llm
#   → Sends the complete prompt to Ollama/Llama3
#   → Returns an AIMessage object
#
# | StrOutputParser()
#   → Extracts just the text string from the AIMessage
#   → Final output is a clean string

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ── Step 8: Run queries ─────────────────────────────────────────────────────
def ask(question: str):
    print(f"\n{'='*60}")
    print(f"Q: {question}")
    print(f"{'='*60}")

    # This single call triggers the ENTIRE chain above
    answer = rag_chain.invoke(question)
    print(f"A: {answer}")

    # Bonus: show what was retrieved (for debugging/learning)
    print(f"\n[Retrieved chunks]:")
    docs = retriever.invoke(question)
    for i, doc in enumerate(docs):
        print(f"  Chunk {i+1}: {doc.page_content[:80]}...")

# Test with questions your documents CAN answer
ask("How many days of leave do I get?")
ask("Can I work from home every day?")
ask("When are performance reviews?")

# Test with a question your documents CANNOT answer
# A well-grounded RAG should say "I don't know" — not hallucinate
ask("What is the company's travel reimbursement policy?")