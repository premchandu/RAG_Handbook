# phase1_bare_llm.py

from langchain_ollama import OllamaLLM

# This is your LLM object. Think of it as an HTTP client
# pointed at your locally running Ollama server (localhost:11434)
# model= tells it which model to route requests to
llm = OllamaLLM(model="llama3.2")

# .invoke() is the actual API call. Sends your string as the prompt,
# returns the model's response as a string.
response = llm.invoke("What is the leave policy at Anthropic?")

print(response)
# The model will either hallucinate an answer or say it doesn't know.
# This is the PROBLEM that RAG solves.