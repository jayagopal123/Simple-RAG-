import hashlib
import os
import dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

dotenv.load_dotenv()

model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = Chroma(
    collection_name="medical_data",
    embedding_function=model,
    persist_directory="./chroma",
    collection_metadata={"hnsw:space": "cosine"},
)

llm_model = ChatOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    model="openai/gpt-oss-20b",
    temperature=0.5,
)


@tool
def search_symptoms(query: str) -> str:
    """Search the indexed symptoms PDF chunks and return the top 3 matches."""
    retrieved_chunks = vectorstore.similarity_search_with_score(query, k=3)
    if not retrieved_chunks:
        return "No matching sources found."

    parts = []
    for i, (doc, score) in enumerate(retrieved_chunks):
        page = doc.metadata.get("page", "?")
        parts.append(
            f"Source {i+1} | page {page} | cosine distance {score:.3f}\n{doc.page_content}"
        )
    return "\n\n_____\n\n".join(parts)


SYSTEM_PROMPT = """You are a medical information assistant. Answer the user's question using ONLY
the results returned by the search_symptoms tool.

Rules you must follow:
1. Always call search_symptoms before answering
2. Base your answer ONLY on the tool results — do not use outside knowledge
3. If the sources don't contain enough information to answer, say exactly: "I don't have enough information to answer this question."
4. Cite sources using [Source N] notation whenever you use information from them
5. If sources contradict each other, mention the contradiction
6. Be concise — answer in 3-5 sentences unless the question requires more detail
7. Never speculate or make assumptions beyond what the sources say"""

agent = create_agent(
    model=llm_model,
    tools=[search_symptoms],
    system_prompt=SYSTEM_PROMPT,
)


def generate_id(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs]


def read_pdf_file(file_name):
    reader = PdfReader(file_name)
    docs = []
    for index, page in enumerate(reader.pages):
        doc = Document(
            page_content=page.extract_text() or "",
            metadata={"source": file_name, "page": index + 1},
        )
        docs.append(doc)
    return docs


def main():
    docs = read_pdf_file("symptoms.pdf")

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=10,
    )
    chunks = splitter.split_documents(docs)

    ids = generate_id(chunks)
    vectorstore.add_documents(chunks, ids=ids)

    while True:
        user_input = input('Ask something (type "q" to terminate): ').strip()

        if user_input.lower() == "q":
            print("Good Luck")
            break

        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]}
        )
        final_message = result["messages"][-1]
        print(final_message.content)


if __name__ == "__main__":
    main()
