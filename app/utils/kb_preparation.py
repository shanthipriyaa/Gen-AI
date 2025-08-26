import ollama
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import re
import os
from PyPDF2 import PdfReader
import docx

class KBPreparation:
    def __init__(self, persist_dir: str = "./data/embeddings"):
        self.persist_dir = persist_dir
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self._init_collection()

    def _init_collection(self):
        """Initialize or get the knowledge base collection"""
        try:
            return self.client.get_or_create_collection("knowledge_base")
        except Exception as e:
            print(f"❌ Error initializing collection: {e}")
            return None

    def _extract_text(self, file_path: str) -> str:
        """Extract text from various document types"""
        try:
            if file_path.endswith('.pdf'):
                with open(file_path, 'rb') as file:
                    reader = PdfReader(file)
                    text = "".join(page.extract_text() for page in reader.pages if page.extract_text())
            elif file_path.endswith('.docx'):
                doc = docx.Document(file_path)
                text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
            elif file_path.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as file:
                    text = file.read()
            else:
                raise ValueError(f"Unsupported file format: {file_path}")
            
            print(f"🔍 Extracted text from {file_path} (first 500 chars): {text[:500]}...")
            print(f"📏 Total length: {len(text)}")
            return text
        except Exception as e:
            print(f"❌ Error extracting text: {e}")
            return ""

    def _chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """Split text into chunks"""
        chunks = []
        for i in range(0, len(text), chunk_size):
            chunks.append(text[i:i + chunk_size])
        return chunks

    def add_document_to_kb(self, file_path: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """Process and add a document to the knowledge base"""
        if not self.collection:
            return {"status": "error", "message": "Knowledge base not initialized"}

        try:
            # Extract text
            text = self._extract_text(file_path)
            if not text.strip():
                return {"status": "error", "message": "No text extracted from document"}

            # Chunk text
            chunks = self._chunk_text(text)
            if not chunks:
                return {"status": "error", "message": "No chunks created"}

            # Generate embeddings
            embeddings = self.embedding_model.encode(chunks).tolist()
            metadatas = [{"source": file_path, **(metadata or {})} for _ in chunks]
            ids = [f"{os.path.basename(file_path)}_{i}" for i in range(len(chunks))]

            # Add to ChromaDB
            self.collection.add(
                embeddings=embeddings,
                documents=chunks,
                metadatas=metadatas,
                ids=ids
            )

            return {
                "status": "success",
                "message": f"Added {len(chunks)} chunks from {file_path}",
                "chunks_added": len(chunks)
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def get_kb_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge base"""
        if not self.collection:
            return {"total_documents": 0, "total_chunks": 0, "sources": {}}

        try:
            count = self.collection.count()
            all_metadatas = self.collection.get(include=['metadatas'])['metadatas']
            sources = {}
            for meta in all_metadatas or []:
                source = meta.get('source', 'Unknown')
                sources[source] = sources.get(source, 0) + 1

            return {
                "total_documents": len(sources),
                "total_chunks": count,
                "sources": {s: {"chunks": c} for s, c in sources.items()}
            }
        except Exception as e:
            print(f"❌ Error getting KB stats: {e}")
            return {"total_documents": 0, "total_chunks": 0, "sources": {}}

class QueryHandler:
    def __init__(self, persist_dir: str = "./data/embeddings"):
        self.persist_dir = persist_dir
        self.embedding_model = None
        self.client = None
        self.collection = None
        
    def _load_embedding_model(self):
        """Load the same embedding model used for KB preparation"""
        if self.embedding_model is None:
            print("Loading search model...")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            print("✅ Search model loaded successfully!")
        return self.embedding_model
    
    def _init_chromadb(self):
        """Initialize ChromaDB client"""
        if self.client is None:
            # Check if the directory exists
            if not os.path.exists(self.persist_dir):
                print(f"❌ Embeddings directory not found: {self.persist_dir}")
                print("Please run kb_preparation.py first from the app directory!")
                return False
                
            self.client = chromadb.PersistentClient(path=self.persist_dir)
            try:
                self.collection = self.client.get_collection("knowledge_base")
                count = self.collection.count()
                print(f"✅ Connected to KB with {count} documents")
                if count == 0:
                    print("⚠️  Knowledge base is empty. Run kb_preparation.py to add documents.")
                    return False
                return True
            except Exception as e:
                print(f"❌ No knowledge base collection found: {e}")
                print("Please run kb_preparation.py first!")
                return False
        return True
    
    def search_knowledge_base(self, query: str, max_results: int = 8) -> List[Dict[str, Any]]:
        """Search the knowledge base for relevant information"""
        if not self._init_chromadb():
            return []
        
        try:
            # Create embedding for the query
            model = self._load_embedding_model()
            query_embedding = model.encode([query]).tolist()
            
            # Search the knowledge base
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=max_results
            )
            
            # Format results
            formatted_results = []
            if results and results['documents']:
                for i in range(len(results['documents'][0])):
                    distance = results['distances'][0][i]
                    similarity = max(0, 1 - distance)  # Ensure non-negative
                    
                    formatted_results.append({
                        'content': results['documents'][0][i],
                        'source': results['metadatas'][0][i].get('source', 'Unknown'),
                        'score': similarity,
                        'distance': distance,
                        'metadata': results['metadatas'][0][i]
                    })
            
            # Sort by score (highest first)
            formatted_results.sort(key=lambda x: x['score'], reverse=True)
            print(f"📊 Found {len(formatted_results)} relevant chunks")
            return formatted_results
            
        except Exception as e:
            print(f"❌ Error searching knowledge base: {e}")
            return []
    
    def combine_relevant_chunks(self, results: List[Dict[str, Any]], max_length: int = 1000) -> str:
        """Combine multiple relevant chunks into comprehensive answer"""
        if not results:
            return ""
        
        combined_content = []
        total_length = 0
        
        for result in results:
            content = result['content'].strip()
            # Lowered threshold since your kb_preparation creates better chunks
            if result['score'] > 0.2 and total_length + len(content) < max_length:
                combined_content.append(content)
                total_length += len(content)
            if total_length >= max_length * 0.8:
                break
        
        return " ".join(combined_content)
    
    def answer_query(self, query: str) -> Dict[str, Any]:
        """Get answer for a query from the knowledge base"""
        print(f"\n🔍 Searching for: '{query}'")
        
        # Search knowledge base
        results = self.search_knowledge_base(query, max_results=10)
        
        # Create base response structure
        base_response = {
            'sources': [],
            'confidence': 0.0,
            'escalate': True,
            'escalation_reason': "No relevant documents found",
            'all_results': [],
            'debug_info': {
                'total_results': 0,
                'best_score': 0.0,
                'avg_score': 0.0,
                'combined_length': 0
            }
        }
        
        if not results:
            base_response['answer'] = "I couldn't find relevant information in the knowledge base. Please make sure documents have been added using kb_preparation.py."
            return base_response
        
        # Get the best result and combined context
        best_result = results[0]
        combined_content = self.combine_relevant_chunks(results[:5])
        
        # Calculate confidence
        avg_score = sum(r['score'] for r in results[:3]) / min(3, len(results))
        confidence = min(0.95, avg_score * 1.2)
        escalate = confidence < 0.4 or best_result['score'] < 0.25
        
        # Generate answer based on confidence
        if confidence > 0.6:
            answer = f"Based on the available information:\n\n{combined_content}"
        elif confidence > 0.4:
            answer = f"Here's what I found (may need clarification):\n\n{combined_content}"
        else:
            answer = f"I found limited information:\n\n{best_result['content']}\n\n(You may want to speak with a human agent for more complete assistance)"
        
        return {
            'answer': answer,
            'sources': list(set([r['source'] for r in results[:5] if r['score'] > 0.2])),
            'confidence': confidence,
            'escalate': escalate,
            'escalation_reason': "Low confidence in answer" if escalate else None,
            'all_results': results[:5],
            'debug_info': {
                'total_results': len(results),
                'best_score': best_result['score'],
                'avg_score': avg_score,
                'combined_length': len(combined_content)
            }
        }

class EnhancedQueryHandler(QueryHandler):
    """Enhanced version with query expansion and Ollama integration"""
    
    def __init__(self, persist_dir: str = "./data/embeddings"):
        super().__init__(persist_dir)
        self.llm = None
        self.ollama_available = self._check_ollama()
    
    def _check_ollama(self):
        """Check if Ollama is available"""
        try:
            models = ollama.list()
            print("✅ Ollama is available")
            
            # Check if llama3.1:8b is available
            model_names = [model['name'] for model in models.get('models', [])]
            if 'llama3.1:8b' in model_names:
                print("✅ llama3.1:8b model found")
            else:
                print("⚠️  llama3.1:8b not found. Available models:", model_names)
                print("Run: ollama pull llama3.1:8b")
            
            self.llm = ollama
            return True
        except Exception as e:
            print(f"❌ Ollama not available: {e}")
            print("Install Ollama and run: ollama pull llama3.1:8b")
            return False
    
    def expand_query(self, query: str) -> List[str]:
        """Create variations of the query for better matching"""
        variations = [query]
        variations.append(query.lower())
        
        # Remove stop words for key terms
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'how', 'what', 'when', 'where', 'why', 'is', 'are', 'was', 'were'}
        key_terms = [word for word in query.lower().split() if word not in stop_words and len(word) > 2]
        if key_terms:
            variations.append(' '.join(key_terms))
        
        return variations
    
    def search_knowledge_base(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """Enhanced search with query variations"""
        if not self._init_chromadb():
            return []
        
        try:
            model = self._load_embedding_model()
            all_results = {}
            
            query_variations = self.expand_query(query)
            print(f"🔄 Searching with {len(query_variations)} query variations")
            
            for variation in query_variations:
                query_embedding = model.encode([variation]).tolist()
                results = self.collection.query(
                    query_embeddings=query_embedding,
                    n_results=max_results
                )
                
                if results and results['documents']:
                    for i in range(len(results['documents'][0])):
                        doc_id = results['ids'][0][i]
                        distance = results['distances'][0][i]
                        if doc_id not in all_results or distance < all_results[doc_id]['distance']:
                            all_results[doc_id] = {
                                'content': results['documents'][0][i],
                                'source': results['metadatas'][0][i].get('source', 'Unknown'),
                                'score': max(0, 1 - distance),
                                'distance': distance,
                                'metadata': results['metadatas'][0][i]
                            }
            
            formatted_results = list(all_results.values())
            formatted_results.sort(key=lambda x: x['score'], reverse=True)
            print(f"📊 Enhanced search found {len(formatted_results)} unique chunks")
            return formatted_results[:max_results]
            
        except Exception as e:
            print(f"❌ Error in enhanced search: {e}")
            return super().search_knowledge_base(query, max_results)
    
    def generate_llm_answer(self, query: str, context: str) -> str:
        """Generate answer using Ollama LLM"""
        if not self.ollama_available:
            return None
        
        try:
            prompt = f"""Based on this resume/document information:

{context}

Please answer this question naturally and professionally: {query}

Instructions:
- Be specific and detailed
- Use information from the context provided
- If information is missing, mention what's available
- Keep response professional and helpful
- Focus on the most relevant details"""

            print("🤖 Generating enhanced answer with Ollama...")
            
            response = self.llm.generate(
                model="llama3.1:8b",
                prompt=prompt
            )
            
            if response and 'response' in response:
                print("✅ Enhanced answer generated successfully!")
                return response['response'].strip()
            else:
                print("❌ Invalid response from Ollama")
                return None
                
        except Exception as e:
            print(f"❌ Error with Ollama generation: {e}")
            print("Falling back to basic answer...")
            return None
    
    def answer_query(self, query: str) -> Dict[str, Any]:
        """Get answer for a query with LLM enhancement"""
        print(f"\n🔍 Enhanced search for: '{query}'")
        
        # Get base response first
        base_result = super().answer_query(query)
        
        # If we have good results and Ollama is available, enhance with LLM
        if (base_result['confidence'] > 0.3 and 
            base_result['all_results'] and 
            self.ollama_available):
            
            context = self.combine_relevant_chunks(base_result['all_results'][:3], max_length=1500)
            llm_answer = self.generate_llm_answer(query, context)
            
            if llm_answer:
                base_result['answer'] = llm_answer
                base_result['enhanced_with_llm'] = True
                print("🎉 Response enhanced with LLM!")
            else:
                base_result['enhanced_with_llm'] = False
                print("📝 Using basic response (LLM enhancement failed)")
        else:
            base_result['enhanced_with_llm'] = False
            if base_result['confidence'] <= 0.3:
                print("⚠️  Low confidence - not using LLM enhancement")
        
        return base_result

if __name__ == "__main__":
    print("🚀 Testing Query Handler System\n" + "="*50)
    
    # First, let's check what's in our current directory
    print(f"📍 Current directory: {os.getcwd()}")
    print(f"📁 Directory contents:")
    for item in sorted(os.listdir('.')):
        if os.path.isdir(item):
            print(f"  📁 {item}/")
        else:
            print(f"  📄 {item}")
    
    # Check if data/embeddings exists
    embeddings_path = "./data/embeddings"
    if os.path.exists(embeddings_path):
        print(f"\n✅ Embeddings directory found: {embeddings_path}")
        print(f"📄 Contents: {os.listdir(embeddings_path)}")
        
        # Initialize KBPreparation and check stats
        kb_prep = KBPreparation()
        stats = kb_prep.get_kb_stats()
        
        print(f"\n📊 Knowledge Base Statistics:")
        print(f"  Total documents: {stats['total_documents']}")
        print(f"  Total chunks: {stats['total_chunks']}")
        print(f"  Sources: {list(stats['sources'].keys())}")
        
        if stats['total_chunks'] == 0:
            print("\n⚠️  Knowledge base is empty!")
            print("Run kb_preparation.py to add documents first or upload a document via the Streamlit app.")
    else:
        print(f"\n❌ Embeddings directory not found: {embeddings_path}")
        print("Please run kb_preparation.py first or create the directory!")
    
    # Choose handler based on Ollama availability
    print(f"\n🔍 Checking Ollama availability...")
    try:
        ollama.list()
        print("🚀 Using Enhanced Handler with Ollama")
        handler = EnhancedQueryHandler()
    except:
        print("🚀 Using Basic Handler (Ollama not available)")
        handler = QueryHandler()
    
    # Test queries specifically for resume/document content
    test_queries = [
        "What are my technical skills?",
        "Tell me about my work experience",
        "What projects have I worked on?",
        "What is my educational background?",
        "What programming languages do I know?",
        "What certifications do I have?",
        "Describe my professional experience"
    ]
    
    print(f"\n🧪 Testing with {len(test_queries)} queries...")
    print("="*50)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n🔍 Query {i}/{len(test_queries)}: '{query}'")
        print("-" * 50)
        
        result = handler.answer_query(query)
        
        print(f"📊 Confidence: {result['confidence']:.2f}")
        print(f"🚨 Escalate: {result['escalate']}")
        print(f"📚 Sources: {result['sources']}")
        print(f"🔧 Debug Info:")
        for key, value in result['debug_info'].items():
            print(f"    {key}: {value}")
        
        if 'enhanced_with_llm' in result:
            print(f"🤖 Enhanced with LLM: {result['enhanced_with_llm']}")
        
        # Show answer
        if result['answer']:
            print(f"\n💬 Answer:")
            print(result['answer'][:500] + "..." if len(result['answer']) > 500 else result['answer'])
        
        print("-" * 30)
    
    print(f"\n✅ Query Handler testing completed!")
    print("\n🎯 Next steps:")
    print("1. Add your resume/documents to the data folder or upload via the Streamlit app.")
    print("2. For Ollama enhancement: ollama pull llama3.1:8b")