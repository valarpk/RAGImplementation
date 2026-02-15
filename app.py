import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI


# ===============================
# STEP 0: Check OpenAI API Key
# ===============================
if "OPENAI_API_KEY" not in os.environ:
    raise ValueError(
        "❌ OPENAI_API_KEY not found.\n\n"
        "Set it using CMD:\n"
        "setx OPENAI_API_KEY \"your_key_here\"\n\n"
        "Then close CMD and reopen."
    )


# ===============================
# STEP 1: Load PDF
# ===============================
pdf_path = r"c:\users\valar\downloads\short_story.pdf"

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"❌ PDF file not found: {pdf_path}")

if os.path.getsize(pdf_path) == 0:
    raise ValueError(f"❌ PDF file is empty (0 bytes): {pdf_path}")

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print(f"✅ Loaded PDF Pages: {len(documents)}")


# ===============================
# STEP 2: Split into chunks
# ===============================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

docs = text_splitter.split_documents(documents)
print(f"✅ Total Chunks Created: {len(docs)}")


# ===============================
# STEP 3: Create Embeddings
# ===============================
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ===============================
# STEP 4: Create FAISS Vector Store
# ===============================
vectorstore = FAISS.from_documents(docs, embeddings)


# ===============================
# STEP 5: Create Retriever
# ===============================
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# ===============================
# STEP 6: OpenAI LLM
# ===============================
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3
)


# ===============================
# STEP 7: Prompt
# ===============================
prompt_template = """
You are a helpful assistant.
Use ONLY the context to answer the question.
If the answer is not in the context, say: "I cannot find it in the PDF."

Context:
{context}

Question:
{question}

Answer:
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)


# ===============================
# STEP 8: Ask Questions in Loop
# ===============================
print("\n✅ PDF Q&A is ready!")
print("Type your question and press Enter.")
print("Type 'exit' to stop.\n")

while True:
    query = input("❓ Ask a question: ").strip()

    if query.lower() in ["exit", "quit", "q"]:
        print("\n👋 Exiting... Bye!")
        break

    # Retrieve relevant docs
    retrieved_docs = retriever.invoke(query)

    # Combine context
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    # Create final prompt
    final_prompt = prompt.format(
        context=context,
        question=query
    )

    # Generate answer
    answer = llm.invoke(final_prompt)

    print("\n📌 Answer:\n")
    print(answer.content)

    print("\n📚 Source Document Chunks:\n")
    for i, doc in enumerate(retrieved_docs, 1):
        print("-" * 50)
        print(f"Chunk {i}:\n")
        print(doc.page_content)

    print("\n" + "=" * 70 + "\n")
