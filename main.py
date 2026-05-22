import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient

# =============================================================================
# Stage 0: Configuration
# =============================================================================
# What: constants, models, script sources, and splitter settings.
# Why:  RAG has several knobs (storage, models, chunk size). Keeping them at the
#       top makes the pipeline easy to tune without hunting through logic.
# =============================================================================

# Local disk path for Qdrant.
# Why not re-scrape every run? Embedding ~500 chunks costs time and API money.
# Persisting vectors means startup is instant after the first index build.
PERSIST_PATH = "./qdrant_db"
COLLECTION_NAME = "dune-scripts"

# Embeddings convert text → numeric vectors so we can search by meaning, not keywords.
# Why text-embedding-3-small? Good quality/cost balance for a learning project.
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Chat model writes the final answer from retrieved script excerpts.
# Why temperature=0? We want factual, consistent answers — not creative improvisation.
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# Script sources from IMSDb (public screenplay archive).
# Why multiple films? Part One + 1984 give broader coverage; Part Two is listed so
# indexing picks it up automatically once IMSDb publishes it.
DUNE_SCRIPTS = [
    {
        "title": "Dune: Part One",
        "url": "https://www.imsdb.com/scripts/Dune-Part-One.html",
    },
    {
        "title": "Dune: Part Two",
        "url": "https://www.imsdb.com/scripts/Dune-Part-Two.html",
    },
    {
        "title": "Dune (1984)",
        "url": "https://www.imsdb.com/scripts/Dune.html",
    },
]

# Text splitter breaks long scripts into retrieval-sized pieces.
# Why chunk at all?
#   - A full script (~200k chars) exceeds LLM context and dilutes retrieval.
#   - Smaller chunks let us fetch only the scenes relevant to a question.
# Why INT./EXT. separators?
#   - Screenplays are structured by scenes; splitting on scene headers keeps
#     dialogue and action together instead of cutting mid-conversation.
# Why overlap=250?
#   - Scenes that straddle a chunk boundary still appear in the next chunk,
#     so we don't lose context at split edges.
# Why add_start_index?
#   - Records where each chunk began in the original script (useful for debugging
#     and future citation features).
SCRIPT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=2500,
    chunk_overlap=250,
    add_start_index=True,
    separators=["\nINT.", "\nEXT.", "\n\n", "\n", " ", ""],
)


# =============================================================================
# Stage 1: Load — scrape raw script text from IMSDb
# =============================================================================
# What: download HTML and extract the screenplay from a <pre> tag.
# Why:  Scripts live on the web, not in this repo. Scraping keeps the project
#       self-contained — add a URL, rerun, and you get fresh source text.
#       IMSDb wraps scripts in <pre>, so that's the reliable extraction point.
# =============================================================================
def load_dune_script(url: str, movie_title: str) -> Document | None:
    """Fetch one script page and return a LangChain Document, or None if missing."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    soup = BeautifulSoup(response.content, "html.parser")
    script_tag = soup.find("pre")
    if script_tag is None:
        return None

    script_raw = script_tag.get_text().strip()
    if not script_raw:
        # Why return None instead of failing? Part Two may not be published yet.
        # Skipping one script should not block the rest of the pipeline.
        return None

    # Why attach metadata.title?
    # Retrieval can later show which film a quote came from (e.g. 2021 vs 1984).
    return Document(page_content=script_raw, metadata={"title": movie_title})


# =============================================================================
# Stage 2: Chunk — split scripts into retrieval-sized pieces
# =============================================================================
# What: load every available script and run the splitter on each.
# Why:  Embedding happens per chunk, not per whole script. This stage is the
#       bridge between raw text (Stage 1) and vector indexing (Stage 3).
# =============================================================================
def load_and_split_scripts() -> list[Document]:
    """Download all available Dune scripts and split them into searchable chunks."""
    all_chunks: list[Document] = []

    for script in DUNE_SCRIPTS:
        document = load_dune_script(script["url"], script["title"])
        if document is None:
            print(f"Skipping unavailable script: {script['title']}")
            continue

        chunks = SCRIPT_SPLITTER.split_documents([document])
        all_chunks.extend(chunks)
        print(
            f"Loaded and split script for {script['title']} into {len(chunks)} chunks."
        )

    if not all_chunks:
        raise RuntimeError("No Dune scripts could be loaded from IMSDb.")

    return all_chunks


# =============================================================================
# Stage 3: Embed & store — index chunks in Qdrant
# =============================================================================
# What: turn each chunk into a vector and save it in a local Qdrant collection.
# Why:  Vector search finds passages semantically similar to the user's question
#       ("Who is Paul?" matches "PAUL ATREIDES" even without exact wording).
#       Qdrant stores vectors + original text so we can retrieve and display them.
# Why reuse existing collection?
#       Re-embedding on every launch would repeat expensive API calls for no gain
#       unless scripts or chunk settings change (delete qdrant_db/ to rebuild).
# =============================================================================
def get_or_create_vectorstore() -> QdrantVectorStore:
    """
    Reuse an existing Qdrant collection when present; otherwise scrape,
    chunk, embed, and persist scripts on first run.
    """
    client = QdrantClient(path=PERSIST_PATH)

    try:
        client.get_collection(collection_name=COLLECTION_NAME)
        print(f"Using existing vector store at {PERSIST_PATH!r}.")
        return QdrantVectorStore(
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
            client=client,
        )
    except Exception:
        # Collection missing → first run. Close client before from_documents
        # opens its own connection to the same path.
        client.close()
        print("Building vector store from Dune scripts (first run only)...")

        chunks = load_and_split_scripts()
        return QdrantVectorStore.from_documents(
            chunks,
            embedding=embeddings,
            path=PERSIST_PATH,
            collection_name=COLLECTION_NAME,
        )


# =============================================================================
# Stage 4: Retrieve + assemble the RAG chain
# =============================================================================
# What: given a question, fetch relevant chunks and pass them to the LLM.
# Why retrieve before generating?
#       LLMs hallucinate on facts they weren't trained on or don't remember.
#       RAG grounds answers in actual script text we inject into the prompt.
# Why k=15?
#       Too few chunks → miss context; too many → noise and token waste.
#       15 is a practical default for screenplay Q&A across two long scripts.
# Why a strict prompt?
#       Forces the model to cite only retrieved excerpts and admit when the
#       answer isn't in the scripts — the core promise of this demo.
# =============================================================================
def build_rag_chain(vectorstore: QdrantVectorStore):
    """Wire retriever + prompt + LLM into a single question-answering chain."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 15})

    template = """
You are a Dune Movie Script Expert. Use ONLY the following script excerpts to answer.
If the answer isn't in the context, say "There is no information about this in the Dune scripts."

Context:
{context}

Question:
{question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(template)

    # Chain flow: question → retriever fills {context} → prompt → LLM → plain text.
    # RunnablePassthrough passes the user's raw question through unchanged.
    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


# =============================================================================
# Stage 5: Generate — interactive Q&A loop
# =============================================================================
# What: read questions from stdin, run the RAG chain, print answers.
# Why interactive?
#       Lets you explore the knowledge base ad hoc — the point of a script expert.
# Why invoke the whole chain at once?
#       LangChain handles retrieve → prompt → generate in one call; we don't
#       manually stitch context strings unless we need custom formatting.
# =============================================================================
def main() -> None:
    vectorstore = get_or_create_vectorstore()
    rag_chain = build_rag_chain(vectorstore)

    print("\n--- The Dune Movie Expert is ready to answer your questions ---")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        query = input("You: ")
        if query.lower() in {"exit", "quit"}:
            break
        if not query.strip():
            continue

        response = rag_chain.invoke(query)
        print(f"\nDune Movie Expert: {response}\n")


if __name__ == "__main__":
    main()
