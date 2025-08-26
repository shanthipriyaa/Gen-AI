import chromadb
from sentence_transformers import SentenceTransformer
import os

class KBDiagnostic:
    def __init__(self, persist_dir: str = "./data/embeddings"):
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_collection("knowledge_base")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def inspect_kb_contents(self, limit=10):
        """Inspect what's actually in the KB"""
        print(f"🔍 Inspecting Knowledge Base Contents")
        print("=" * 50)
        
        # Get all documents
        results = self.collection.get(limit=limit)
        
        print(f"Total documents in KB: {self.collection.count()}")
        print(f"Showing first {limit} documents:")
        print("-" * 50)
        
        for i, doc in enumerate(results['documents']):
            metadata = results['metadatas'][i] if i < len(results['metadatas']) else {}
            doc_id = results['ids'][i] if i < len(results['ids']) else "unknown"
            
            print(f"\nDocument {i+1}:")
            print(f"ID: {doc_id}")
            print(f"Source: {metadata.get('source', 'Unknown')}")
            print(f"Length: {len(doc)} characters")
            print(f"Preview: {doc[:200]}...")
            print("-" * 30)
    
    def test_search_functionality(self, test_query="technical skills"):
        """Test if search is working at all"""
        print(f"\n🔍 Testing Search Functionality")
        print("=" * 50)
        
        print(f"Test query: '{test_query}'")
        
        # Create embedding
        query_embedding = self.embedding_model.encode([test_query]).tolist()
        
        # Search
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=5
        )
        
        print(f"Found {len(results['documents'][0])} results")
        
        for i, doc in enumerate(results['documents'][0]):
            distance = results['distances'][0][i]
            similarity = 1 - distance
            metadata = results['metadatas'][0][i]
            
            print(f"\nResult {i+1}:")
            print(f"Similarity Score: {similarity:.3f}")
            print(f"Distance: {distance:.3f}")
            print(f"Source: {metadata.get('source', 'Unknown')}")
            print(f"Content: {doc[:150]}...")
            print("-" * 30)
    
    def check_embedding_quality(self):
        """Check if embeddings exist and are valid"""
        print(f"\n🔍 Checking Embedding Quality")
        print("=" * 50)
        
        # Get a few documents with their embeddings
        results = self.collection.get(limit=3, include=['documents', 'embeddings', 'metadatas'])
        
        for i, doc in enumerate(results['documents']):
            embedding = results['embeddings'][i] if i < len(results['embeddings']) else None
            
            print(f"\nDocument {i+1}:")
            print(f"Has embedding: {embedding is not None}")
            if embedding:
                print(f"Embedding dimension: {len(embedding)}")
                print(f"Embedding sample: {embedding[:5]}...")
            print(f"Document length: {len(doc)}")
            print(f"Document preview: {doc[:100]}...")
            print("-" * 30)
    
    def run_full_diagnostic(self):
        """Run complete diagnostic"""
        print("🚀 Knowledge Base Full Diagnostic")
        print("=" * 60)
        
        try:
            self.inspect_kb_contents(5)
            self.check_embedding_quality()
            self.test_search_functionality("technical skills")
            self.test_search_functionality("projects")
            self.test_search_functionality("experience")
            
            print("\n✅ Diagnostic completed!")
            
        except Exception as e:
            print(f"❌ Error during diagnostic: {e}")

if __name__ == "__main__":
    # Check if running from utils directory
    if os.path.exists("./data/embeddings"):
        diagnostic = KBDiagnostic("./data/embeddings")
    elif os.path.exists("../data/embeddings"):
        diagnostic = KBDiagnostic("../data/embeddings")
    else:
        print("❌ Could not find embeddings directory")
        exit(1)
    
    diagnostic.run_full_diagnostic()