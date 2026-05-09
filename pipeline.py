import os
import time
import requests
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()  # reads OPENAI_API_KEY from .env

BASE_URL = "https://api.reccobeats.com"


# ─── ReccoBeats helpers ───────────────────────────────────────────────

def search_artist(name: str) -> dict | None:
    """Search for an artist by name, return their ID and info."""
    resp = requests.get(f"{BASE_URL}/v1/artist/search", params={"searchText": name})
    resp.raise_for_status()
    data = resp.json()
    # API returns a list; take the first match
    artists = data.get("content", data) if isinstance(data, dict) else data
    if not artists:
        print(f"No artist found for '{name}'")
        return None
    exact = next((a for a in artists if a.get("name", "").lower() == name.lower()), None)
    artist = exact or artists[0]
    print(f"Found artist: {artist.get('name')} (ID: {artist.get('id')})")
    return artist


def get_artist_tracks(artist_id: str) -> list[dict]:
    """Get all tracks for an artist."""
    resp = requests.get(f"{BASE_URL}/v1/artist/{artist_id}/track")
    resp.raise_for_status()
    data = resp.json()
    tracks = data.get("content", data) if isinstance(data, dict) else data
    print(f"Found {len(tracks)} tracks")
    return tracks


def get_audio_features(track_id: str) -> dict | None:
    """Fetch audio features for a single track."""
    try:
        resp = requests.get(f"{BASE_URL}/v1/track/{track_id}/audio-features")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"  Warning: could not fetch features for track {track_id}: {e}")
        return None


# ─── Build LangChain Documents ────────────────────────────────────────

def build_documents(artist_name: str, tracks: list[dict]) -> list[Document]:
    """
    For each track, fetch audio features and create a LangChain Document.
    The page_content is a human-readable description; metadata holds raw numbers
    so we can filter/aggregate later.
    """
    docs = []
    for i, track in enumerate(tracks):
        track_id = track.get("id")
        track_name = track.get("name", "Unknown")
        album_name = track.get("albumName", "Unknown album")

        print(f"  [{i+1}/{len(tracks)}] Fetching features for: {track_name}")
        features = get_audio_features(track_id)

        if not features:
            continue

        # Build a natural-language description of the track's features.
        # This is what gets embedded — richer text = better retrieval.
        content = (
            f"Track: {track_name}\n"
            f"Artist: {artist_name}\n"
            f"Album: {album_name}\n"
            f"Audio profile:\n"
            f"  - Danceability: {features.get('danceability', 'N/A')} "
            f"(0=least danceable, 1=most danceable)\n"
            f"  - Energy: {features.get('energy', 'N/A')} "
            f"(0=calm/soft, 1=loud/intense)\n"
            f"  - Valence: {features.get('valence', 'N/A')} "
            f"(0=dark/sad, 1=happy/euphoric)\n"
            f"  - Acousticness: {features.get('acousticness', 'N/A')} "
            f"(0=electronic, 1=fully acoustic)\n"
            f"  - Instrumentalness: {features.get('instrumentalness', 'N/A')} "
            f"(0=vocal, 1=instrumental)\n"
            f"  - Speechiness: {features.get('speechiness', 'N/A')} "
            f"(0=music, 1=spoken word)\n"
            f"  - Liveness: {features.get('liveness', 'N/A')} "
            f"(higher = sounds like live performance)\n"
            f"  - Loudness: {features.get('loudness', 'N/A')} dB\n"
            f"  - Tempo: {features.get('tempo', 'N/A')} BPM\n"
        )

        metadata = {
            "track_id": track_id,
            "track_name": track_name,
            "artist": artist_name,
            "album": album_name,
            **{k: v for k, v in features.items() if isinstance(v, (int, float))},
        }

        docs.append(Document(page_content=content, metadata=metadata))
        time.sleep(0.2)  # be polite to the free API

    print(f"\nBuilt {len(docs)} documents with audio features.")
    return docs


# ─── Embed + store in Chroma ──────────────────────────────────────────

def build_vector_store(docs: list[Document], artist_name: str) -> Chroma:
    """Embed documents and store in a local ChromaDB collection."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    collection_name = artist_name.lower().replace(" ", "_")

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory="./chroma_db",
    )
    print(f"Stored {len(docs)} documents in ChromaDB (collection: '{collection_name}')")
    return vector_store


def load_vector_store(artist_name: str) -> Chroma:
    """Load an existing ChromaDB collection (skip re-fetching the API)."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    collection_name = artist_name.lower().replace(" ", "_")
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory="./chroma_db",
    )


# ─── RAG chain + fingerprint prompt ────────────────────────────────────

FINGERPRINT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a music analyst specialising in sonic identity. "
        "When a user names an artist, assume they mean the most commercially well-known "
        "artist with that name (e.g. 'Drake' means the Grammy-winning Canadian rapper "
        "Aubrey Drake Graham, 'The Weeknd' means Abel Tesfaye, etc.). "
        "Ground your analysis in the audio feature data provided — do not invent facts.",
    ),
    (
        "human",
        "Audio feature data for {question}:\n{context}\n\n"
        "Write a sonic fingerprint (3-5 paragraphs) covering: overall energy and mood, "
        "rhythmic identity, acoustic vs electronic character, emotional range, and one "
        "defining signature that makes this artist unmistakable.",
    ),
])


def build_rag_chain(vector_store: Chroma):
    """Build the RAG chain with our fingerprint prompt."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
    retriever = vector_store.as_retriever(search_kwargs={"k": 15})

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | FINGERPRINT_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain


# ─── Main entry point ─────────────────────────────────────────────────

def generate_fingerprint(artist_name: str, force_refresh: bool = False) -> str:
    """
    Full pipeline: search → fetch → embed → RAG → fingerprint.

    Set force_refresh=True to re-fetch from the API even if a local
    ChromaDB collection already exists.
    """
    chroma_path = f"./chroma_db/{artist_name.lower().replace(' ', '_')}"

    if not force_refresh and os.path.exists("./chroma_db"):
        print(f"Loading existing vector store for '{artist_name}'...")
        vector_store = load_vector_store(artist_name)
    else:
        print(f"\n=== Fetching data for: {artist_name} ===")
        artist = search_artist(artist_name)
        if not artist:
            return "Artist not found."

        tracks = get_artist_tracks(artist["id"])
        if not tracks:
            return "No tracks found for this artist."

        # Limit to first 40 tracks to keep things fast on a first run
        tracks = tracks[:40]

        print(f"\n=== Fetching audio features ===")
        docs = build_documents(artist_name, tracks)
        if not docs:
            return "Could not retrieve audio features for any tracks."

        print(f"\n=== Embedding and storing in ChromaDB ===")
        vector_store = build_vector_store(docs, artist_name)

    print(f"\n=== Generating sonic fingerprint via RAG ===")
    chain = build_rag_chain(vector_store)
    result = chain.invoke(f"What is the sonic fingerprint of {artist_name}?")
    return result


# ─── Run it ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    artist = input("Enter artist name: ").strip()
    fingerprint = generate_fingerprint(artist)
    print("\n" + "═" * 60)
    print(f"SONIC FINGERPRINT: {artist.upper()}")
    print("═" * 60)
    print(fingerprint)
