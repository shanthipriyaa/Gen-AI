import chromadb
from sentence_transformers import SentenceTransformer
import PyPDF2
import os
import shutil

class FreshKBSetup:
    def __init__(self):
        self.persist_dir = "./data/embeddings"
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
    def reset_knowledge_base(self):
        """Completely reset the knowledge base"""
        print("Resetting knowledge base...")
        
        # Remove existing embeddings directory
        if os.path.exists(self.persist_dir):
            shutil.rmtree(self.persist_dir)
            print(f"Removed existing KB at {self.persist_dir}")
        
        # Create fresh directory
        os.makedirs(self.persist_dir, exist_ok=True)
        print(f"Created fresh KB directory at {self.persist_dir}")
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.create_collection(
            name="knowledge_base",
            metadata={"description": "Fresh AI Agent knowledge base"}
        )
        print("Created fresh ChromaDB collection")
    
    def extract_text_from_pdf(self, pdf_path):
        """Extract text from PDF"""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    text += page_text + "\n"
                return text
        except Exception as e:
            print(f"Error reading PDF {pdf_path}: {e}")
            return ""
    
    def clean_and_chunk_text(self, text, chunk_size=300):
        """Clean text and create meaningful chunks"""
        if not text:
            return []
        
        # Basic cleaning
        text = text.replace('\n\n', '\n').replace('\t', ' ')
        text = ' '.join(text.split())  # Normalize whitespace
        
        # Split into sentences roughly
        sentences = []
        current = ""
        
        for char in text:
            current += char
            if char in '.!?' and len(current) > 50:
                sentences.append(current.strip())
                current = ""
        
        if current.strip():
            sentences.append(current.strip())
        
        # Group sentences into chunks
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
            else:
                current_chunk += sentence + " "
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        # Filter out very short chunks
        meaningful_chunks = [chunk for chunk in chunks if len(chunk) > 20]
        
        return meaningful_chunks
    
    def add_resume_to_kb(self, resume_path):
        """Add resume to knowledge base with proper processing"""
        print(f"Processing resume: {resume_path}")
        
        if not os.path.exists(resume_path):
            print(f"File not found: {resume_path}")
            return False
        
        # Extract text
        if resume_path.lower().endswith('.pdf'):
            text = self.extract_text_from_pdf(resume_path)
        else:
            with open(resume_path, 'r', encoding='utf-8') as f:
                text = f.read()
        
        if not text.strip():
            print("No text extracted from resume")
            return False
        
        print(f"Extracted {len(text)} characters")
        
        # Create chunks
        chunks = self.clean_and_chunk_text(text, chunk_size=250)
        print(f"Created {len(chunks)} chunks")
        
        if not chunks:
            print("No meaningful chunks created")
            return False
        
        # Show sample chunks
        print("\nSample chunks:")
        for i, chunk in enumerate(chunks[:3]):
            print(f"Chunk {i+1}: {chunk[:100]}...")
        
        # Create embeddings
        print("Creating embeddings...")
        embeddings = self.embedding_model.encode(chunks).tolist()
        print(f"Created {len(embeddings)} embeddings")
        
        # Prepare metadata
        source_name = os.path.basename(resume_path)
        ids = [f"resume_chunk_{i:03d}" for i in range(len(chunks))]
        metadatas = [{"source": source_name, "chunk_id": i, "type": "resume"} for i in range(len(chunks))]
        
        # Add to ChromaDB
        self.collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas
        )
        
        print(f"Successfully added {len(chunks)} chunks to knowledge base")
        return True
    
    def test_search(self, query="technical skills"):
        """Test the search functionality"""
        print(f"\nTesting search with query: '{query}'")
        
        # Create embedding for query
        query_embedding = self.embedding_model.encode([query]).tolist()
        
        # Search
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=3
        )
        
        print(f"Found {len(results['documents'][0])} results:")
        
        for i, doc in enumerate(results['documents'][0]):
            distance = results['distances'][0][i]
            similarity = 1 - distance
            print(f"\nResult {i+1} (similarity: {similarity:.3f}):")
            print(f"Content: {doc[:150]}...")
    
    def setup_fresh_kb(self, resume_path):
        """Complete fresh setup"""
        print("Setting up fresh knowledge base...")
        print("=" * 50)
        
        # Reset KB
        self.reset_knowledge_base()
        
        # Add resume
        success = self.add_resume_to_kb(resume_path)
        
        if success:
            # Test search
            self.test_search("technical skills")
            self.test_search("experience")
            self.test_search("projects")
            
            print("\nKnowledge base setup completed successfully!")
            return True
        else:
            print("Failed to set up knowledge base")
            return False

if __name__ == "__main__":
    setup = FreshKBSetup()
    
    # Look for resume files
    possible_resumes = []
    
    # Check current directory and parent
    for directory in [".", ".."]:
        if os.path.exists(directory):
            for file in os.listdir(directory):
                if file.lower().endswith(('.pdf', '.txt')) and 'resume' in file.lower():
                    possible_resumes.append(os.path.join(directory, file))
    
    print("Found potential resume files:")
    for resume in possible_resumes:
        print(f"  - {resume}")
    
    if possible_resumes:
        # Use the first resume found
        resume_path = possible_resumes[0]
        print(f"\nUsing: {resume_path}")
        setup.setup_fresh_kb(resume_path)
    else:
        print("\nNo resume files found. Please ensure you have a resume file with 'resume' in the name.")
        print("Expected locations: current directory or parent directory")
        print("Supported formats: .pdf, .txt")