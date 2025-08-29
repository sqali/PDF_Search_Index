import streamlit as st
import PyPDF2
import chromadb
from chromadb.config import Settings
import numpy as np
import tempfile
import os
import time
from typing import List, Tuple
import uuid
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import hashlib

# Page config
st.set_page_config(
    page_title="PDF Semantic Search",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        color: white;
        text-align: center;
        margin: 0;
    }
    .stat-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
    }
    .search-result {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        border-left: 4px solid #28a745;
    }
    .similarity-score {
        color: #667eea;
        font-weight: bold;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'embeddings_ready' not in st.session_state:
    st.session_state.embeddings_ready = False
if 'chroma_client' not in st.session_state:
    st.session_state.chroma_client = None
if 'collection' not in st.session_state:
    st.session_state.collection = None
if 'vectorizer' not in st.session_state:
    st.session_state.vectorizer = None
if 'chunk_embeddings' not in st.session_state:
    st.session_state.chunk_embeddings = None
if 'chunks' not in st.session_state:
    st.session_state.chunks = []
if 'document_stats' not in st.session_state:
    st.session_state.document_stats = {}

@st.cache_resource
def setup_nltk():
    """Setup NLTK data"""
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        return True
    except:
        return False

@st.cache_resource
def create_embedding_model():
    """Create TF-IDF vectorizer for embeddings"""
    try:
        # Setup NLTK
        setup_nltk()
        
        # Create TF-IDF vectorizer with good parameters for semantic search
        vectorizer = TfidfVectorizer(
            max_features=5000,  # Limit vocabulary size
            ngram_range=(1, 2),  # Use unigrams and bigrams
            stop_words='english',
            min_df=1,  # Minimum document frequency
            max_df=0.95,  # Maximum document frequency
            sublinear_tf=True,  # Use sublinear scaling
            use_idf=True
        )
        return vectorizer
    except Exception as e:
        st.error(f"Error creating embedding model: {e}")
        return None

@st.cache_resource
def initialize_chromadb():
    """Initialize ChromaDB client"""
    try:
        # Create persistent ChromaDB client
        client = chromadb.PersistentClient(path="./chroma_db")
        return client
    except Exception as e:
        st.error(f"Error initializing ChromaDB: {e}")
        return None

def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from uploaded PDF file"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(pdf_file.getvalue())
            tmp_file_path = tmp_file.name
        
        # Extract text using PyPDF2
        text = ""
        with open(tmp_file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
        
        # Clean up temp file
        os.unlink(tmp_file_path)
        
        return text.strip()
    
    except Exception as e:
        st.error(f"Error extracting text from PDF: {e}")
        return ""

def preprocess_text(text: str) -> str:
    """Clean and preprocess text for better embeddings"""
    # Remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?;:]', ' ', text)
    
    # Convert to lowercase
    text = text.lower()
    
    return text

def create_text_chunks(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks"""
    # Preprocess text first
    text = preprocess_text(text)
    
    # Split by sentences first, then combine into chunks
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        # If adding this sentence would exceed chunk size, save current chunk
        if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            # Start new chunk with overlap (last few sentences)
            overlap_text = ' '.join(current_chunk.split()[-overlap:])
            current_chunk = overlap_text + " " + sentence
        else:
            current_chunk += " " + sentence
    
    # Add the last chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    
    return [chunk for chunk in chunks if len(chunk.split()) > 10]  # Filter very short chunks

def process_pdf_and_store_embeddings(pdf_file, collection_name: str = "pdf_documents"):
    """Process PDF and store embeddings in ChromaDB"""
    
    # Initialize vectorizer and ChromaDB if not already done
    if st.session_state.vectorizer is None:
        st.session_state.vectorizer = create_embedding_model()
    
    if st.session_state.chroma_client is None:
        st.session_state.chroma_client = initialize_chromadb()
    
    if not st.session_state.vectorizer or not st.session_state.chroma_client:
        return False
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Step 1: Extract text
        status_text.text("📄 Extracting text from PDF...")
        progress_bar.progress(10)
        
        text = extract_text_from_pdf(pdf_file)
        if not text:
            st.error("Could not extract text from PDF")
            return False
        
        # Step 2: Create chunks
        status_text.text("✂️ Creating text chunks...")
        progress_bar.progress(25)
        
        chunks = create_text_chunks(text, chunk_size=1000, overlap=100)
        st.session_state.chunks = chunks
        
        # Step 3: Create/get collection
        status_text.text("🗃️ Setting up database collection...")
        progress_bar.progress(40)
        
        try:
            # Delete existing collection if it exists
            st.session_state.chroma_client.delete_collection(collection_name)
        except:
            pass  # Collection might not exist
        
        # Create new collection
        st.session_state.collection = st.session_state.chroma_client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        # Step 4: Generate embeddings using TF-IDF
        status_text.text("🧠 Generating TF-IDF embeddings...")
        progress_bar.progress(50)
        
        # Fit TF-IDF on all chunks and transform
        tfidf_matrix = st.session_state.vectorizer.fit_transform(chunks)
        st.session_state.chunk_embeddings = tfidf_matrix
        
        # Convert sparse matrix to dense for ChromaDB
        embeddings_dense = tfidf_matrix.toarray()
        
        # Prepare data for ChromaDB
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [
            {
                "chunk_index": i, 
                "text_length": len(chunk),
                "word_count": len(chunk.split())
            } 
            for i, chunk in enumerate(chunks)
        ]
        
        # Step 5: Store in ChromaDB
        status_text.text("💾 Storing embeddings in database...")
        progress_bar.progress(75)
        
        # Add to collection in batches
        batch_size = 50  # Smaller batches for TF-IDF vectors
        for i in range(0, len(chunks), batch_size):
            batch_end = min(i + batch_size, len(chunks))
            
            st.session_state.collection.add(
                embeddings=embeddings_dense[i:batch_end].tolist(),
                documents=chunks[i:batch_end],
                ids=ids[i:batch_end],
                metadatas=metadatas[i:batch_end]
            )
            
            progress = 75 + (25 * batch_end / len(chunks))
            progress_bar.progress(int(progress))
        
        # Update stats
        st.session_state.document_stats = {
            "total_chunks": len(chunks),
            "total_words": sum(len(chunk.split()) for chunk in chunks),
            "total_characters": sum(len(chunk) for chunk in chunks),
            "embedding_dimension": embeddings_dense.shape[1],
            "vocabulary_size": len(st.session_state.vectorizer.vocabulary_)
        }
        
        status_text.text("✅ Successfully processed PDF!")
        progress_bar.progress(100)
        
        st.session_state.embeddings_ready = True
        time.sleep(1)  # Brief pause to show completion
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        return True
        
    except Exception as e:
        st.error(f"Error processing PDF: {e}")
        progress_bar.empty()
        status_text.empty()
        return False

def perform_semantic_search(query: str, n_results: int = 5) -> List[Tuple[str, float, dict]]:
    """Perform semantic search using TF-IDF and ChromaDB"""
    
    if not st.session_state.embeddings_ready or not st.session_state.collection or not st.session_state.vectorizer:
        return []
    
    try:
        # Preprocess query
        processed_query = preprocess_text(query)
        
        # Transform query using the fitted vectorizer
        query_vector = st.session_state.vectorizer.transform([processed_query])
        
        # Convert to dense array for ChromaDB
        query_embedding = query_vector.toarray()
        
        # Search in ChromaDB
        results = st.session_state.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results,
            include=["documents", "distances", "metadatas"]
        )
        
        # Format results
        search_results = []
        for i in range(len(results['documents'][0])):
            document = results['documents'][0][i]
            # Convert distance to similarity (ChromaDB returns distances)
            distance = results['distances'][0][i]
            similarity = 1 - distance  # Convert cosine distance to similarity
            metadata = results['metadatas'][0][i]
            
            search_results.append((document, similarity, metadata))
        
        return search_results
        
    except Exception as e:
        st.error(f"Search error: {e}")
        return []

def highlight_text(text: str, query: str) -> str:
    """Highlight query terms in text"""
    import re
    
    # Simple highlighting - split query into words and highlight each
    query_words = query.lower().split()
    highlighted_text = text
    
    for word in query_words:
        if len(word) > 2:  # Only highlight words longer than 2 characters
            pattern = re.compile(re.escape(word), re.IGNORECASE)
            highlighted_text = pattern.sub(f"**{word.upper()}**", highlighted_text)
    
    return highlighted_text

# Main UI
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>📄 PDF Semantic Search System</h1>
        <p style="text-align: center; color: white; margin: 0; opacity: 0.9;">
            Upload PDF → Generate Embeddings → Store in ChromaDB → Semantic Search
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Vectorizer info
        if st.session_state.vectorizer:
            st.success("✅ TF-IDF vectorizer ready")
        else:
            st.warning("⏳ Loading TF-IDF vectorizer...")
        
        # ChromaDB info
        if st.session_state.chroma_client:
            st.success("✅ ChromaDB connected")
        else:
            st.warning("⏳ Connecting to ChromaDB...")
        
        st.markdown("---")
        
        # Document stats
        if st.session_state.embeddings_ready and st.session_state.document_stats:
            st.header("📊 Document Stats")
            stats = st.session_state.document_stats
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Text Chunks", stats['total_chunks'])
                st.metric("Total Words", f"{stats['total_words']:,}")
            
            with col2:
                st.metric("Characters", f"{stats['total_characters']:,}")
                st.metric("Vocabulary", f"{stats.get('vocabulary_size', 0):,}")
        
        st.markdown("---")
        st.markdown("### 🔧 Advanced Options")
        search_results_count = st.slider("Search Results", 3, 20, 5)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload PDF")
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=['pdf'],
            help="Upload a PDF document to create searchable embeddings"
        )
        
        if uploaded_file is not None:
            st.info(f"**File:** {uploaded_file.name}")
            st.info(f"**Size:** {uploaded_file.size / 1024:.1f} KB")
            
            if st.button("🚀 Process PDF", type="primary"):
                with st.spinner("Processing PDF..."):
                    success = process_pdf_and_store_embeddings(uploaded_file)
                    
                if success:
                    st.success("🎉 PDF processed successfully!")
                    st.balloons()
    
    with col2:
        st.header("🔍 Semantic Search")
        
        if st.session_state.embeddings_ready:
            search_query = st.text_input(
                "Enter your search query:",
                placeholder="e.g., 'machine learning algorithms'",
                help="Enter any text - the system will find semantically similar content"
            )
            
            col_search, col_clear = st.columns([3, 1])
            
            with col_search:
                search_button = st.button("🔎 Search", type="primary")
            
            with col_clear:
                if st.button("🗑️ Clear"):
                    st.rerun()
            
            if search_button and search_query:
                with st.spinner("Searching..."):
                    results = perform_semantic_search(search_query, search_results_count)
                
                if results:
                    st.success(f"Found {len(results)} relevant results")
                    
                    # Display results
                    for i, (document, similarity, metadata) in enumerate(results):
                        with st.container():
                            st.markdown(f"""
                            <div class="search-result">
                                <div class="similarity-score">
                                    🎯 Similarity: {similarity:.1%} | Chunk: {metadata['chunk_index'] + 1} | Words: {metadata['word_count']}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Highlight and display text
                            highlighted = highlight_text(document, search_query)
                            st.markdown(highlighted)
                            
                            if i < len(results) - 1:
                                st.markdown("---")
                
                else:
                    st.warning("No results found. Try a different query.")
        
        else:
            st.info("👆 Please upload and process a PDF first to enable search")
    
    # Instructions
    if not st.session_state.embeddings_ready:
        st.markdown("---")
        st.header("📝 How to Use")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **Step 1: Upload**
            - Click "Choose a PDF file"
            - Select your document
            - Click "Process PDF"
            """)
        
        with col2:
            st.markdown("""
            **Step 2: Wait**
            - Text extraction
            - Embedding generation
            - ChromaDB storage
            """)
        
        with col3:
            st.markdown("""
            **Step 3: Search**
            - Enter any query
            - Get semantic results
            - Ranked by similarity
            """)

if __name__ == "__main__":
    main()

# Requirements.txt content (save this in a separate file):
"""
streamlit>=1.28.0
PyPDF2>=3.0.1
chromadb>=0.4.0
scikit-learn>=1.3.0
nltk>=3.8.1
numpy>=1.24.0
"""