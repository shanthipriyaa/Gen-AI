import ollama
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import re
import os

class QueryHandler:
    def __init__(self, persist_dir: str = "../data/embeddings"):  # Fixed path
        self.persist_dir = persist_dir
        self.embedding_model = None
        self.client = None
        self.collection = None
        
    def _load_embedding_model(self):
        """Load the same embedding model used for KB preparation"""
        if self.embedding_model is None:
            print("Loading search model...")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        return self.embedding_model
    
    def _init_chromadb(self):
        """Initialize ChromaDB client"""
        if self.client is None:
            # Check if the directory exists
            if not os.path.exists(self.persist_dir):
                print(f"Embeddings directory not found: {self.persist_dir}")
                return False
                
            self.client = chromadb.PersistentClient(path=self.persist_dir)
            try:
                self.collection = self.client.get_collection("knowledge_base")
                print(f"Connected to KB with {self.collection.count()} documents")
                return True
            except Exception as e:
                print(f"No knowledge base found: {e}")
                print("Please run the KB preparation script first.")
                return False
        return True
    
    def search_knowledge_base(self, query: str, max_results: int = 8) -> List[Dict[str, Any]]:
        """Search the knowledge base for relevant information - IMPROVED"""
        if not self._init_chromadb():
            return []
        
        # Create embedding for the query
        model = self._load_embedding_model()
        query_embedding = model.encode([query]).tolist()
        
        # Search the knowledge base with MORE results
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=max_results
        )
        
        # Format results with better scoring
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
        return formatted_results
    
    def combine_relevant_chunks(self, results: List[Dict[str, Any]], max_length: int = 1000) -> str:
        """Combine multiple relevant chunks into comprehensive answer"""
        if not results:
            return ""
        
        combined_content = []
        total_length = 0
        
        for result in results:
            content = result['content'].strip()
            if result['score'] > 0.3 and total_length + len(content) < max_length:
                combined_content.append(content)
                total_length += len(content)
            if total_length >= max_length * 0.8:
                break
        
        return " ".join(combined_content)
    
    def answer_query(self, query: str) -> Dict[str, Any]:
        """Get answer for a query from the knowledge base - IMPROVED"""
        print(f"\n🔍 Searching for: '{query}'")
        
        # Search knowledge base with more results
        results = self.search_knowledge_base(query, max_results=10)
        
        if not results:
            return {
                'answer': "I couldn't find relevant information in the knowledge base for your query.",
                'sources': [],
                'confidence': 0.0,
                'escalate': True,
                'escalation_reason': "No relevant documents found",
                'all_results': [],
                'debug_info': {  # Fixed: Added debug_info for empty results
                    'total_results': 0,
                    'best_score': 0.0,
                    'avg_score': 0.0,
                    'combined_length': 0
                }
            }
        
        # Get the best result and combined context
        best_result = results[0]
        combined_content = self.combine_relevant_chunks(results[:5])
        
        # FIXED: Better confidence calculation
        avg_score = sum(r['score'] for r in results[:3]) / min(3, len(results))
        confidence = min(0.95, avg_score * 1.2)
        escalate = confidence < 0.4 or best_result['score'] < 0.3
        
        if confidence > 0.6:
            answer = f"Based on the available information:\n\n{combined_content}"
        elif confidence > 0.4:
            answer = f"Here's what I found (may need clarification):\n\n{combined_content}"
        else:
            answer = f"I found limited information:\n\n{best_result['content']}\n\n(You may want to speak with a human agent for more complete assistance)"
        
        return {
            'answer': answer,
            'sources': list(set([r['source'] for r in results[:5]])),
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
    """Enhanced version with query expansion and better matching"""
    
    def __init__(self, persist_dir: str = "../data/embeddings"):  # Fixed path
        super().__init__(persist_dir)
        self.llm = ollama
    
    def expand_query(self, query: str) -> List[str]:
        """Create variations of the query for better matching"""
        variations = [query]
        variations.append(query.lower())
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'how', 'what', 'when', 'where', 'why', 'is', 'are', 'was', 'were'}
        key_terms = [word for word in query.lower().split() if word not in stop_words and len(word) > 2]
        if key_terms:
            variations.append(' '.join(key_terms))
        return variations
    
    def search_knowledge_base(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """Enhanced search with query variations"""
        if not self._init_chromadb():
            return []
        
        model = self._load_embedding_model()
        all_results = {}
        
        query_variations = self.expand_query(query)
        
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
        return formatted_results[:max_results]
    
    def answer_query(self, query: str) -> Dict[str, Any]:
        """Get answer for a query with natural language generation"""
        print(f"\n🔍 Searching for: '{query}'")
        
        # Search knowledge base with more results
        results = self.search_knowledge_base(query, max_results=10)
        
        if not results:
            return {
                'answer': "I couldn't find relevant information in the knowledge base for your query.",
                'sources': [],
                'confidence': 0.0,
                'escalate': True,
                'escalation_reason': "No relevant documents found",
                'all_results': [],
                'debug_info': {  # Fixed: Added debug_info for empty results
                    'total_results': 0,
                    'best_score': 0.0,
                    'avg_score': 0.0,
                    'combined_length': 0
                }
            }
        
        # Get the best result and combined context
        best_result = results[0]
        combined_content = self.combine_relevant_chunks(results[:5])
        
        # Confidence calculation
        avg_score = sum(r['score'] for r in results[:3]) / min(3, len(results))
        confidence = min(0.95, avg_score * 1.2)
        escalate = confidence < 0.4 or best_result['score'] < 0.3
        
        # Generate natural answer using Ollama - with error handling
        try:
            prompt = f"""Based on this resume information:
{combined_content}

Please answer this question naturally and concisely: {query}

Keep the response focused and helpful."""

            print("🤖 Generating answer with Ollama...")
            generated_response = self.llm.generate(
                model="llama3.1:8b",
                prompt=prompt
            )
            
            answer = generated_response['response']
            print("✅ Answer generated successfully!")
            
        except Exception as e:
            print(f"❌ Error with Ollama: {e}")
            print("📝 Falling back to basic answer...")
            # Fallback to basic answer
            if confidence > 0.6:
                answer = f"Based on the available information:\n\n{combined_content}"
            elif confidence > 0.4:
                answer = f"Here's what I found (may need clarification):\n\n{combined_content}"
            else:
                answer = f"I found limited information:\n\n{best_result['content']}\n\n(You may want to speak with a human agent for more complete assistance)"
        
        return {
            'answer': answer,
            'sources': list(set([r['source'] for r in results[:5]])),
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

if __name__ == "__main__":
    print("🚀 Testing Enhanced Query Handler\n" + "="*50)
    
    # Check if we have Ollama available
    try:
        ollama.list()
        print("✅ Ollama is available")
        use_enhanced = True
    except:
        print("❌ Ollama not available, using basic handler")
        use_enhanced = False
    
    if use_enhanced:
        handler = EnhancedQueryHandler()
    else:
        handler = QueryHandler()
    
    test_queries = [
        "what are my projects",
        "tell me about my experience", 
        "what skills do I have",
        "show me my education",
        "what is my work history"
    ]
    
    for query in test_queries:
        print(f"\n🔍 Query: '{query}'")
        print("-" * 50)
        result = handler.answer_query(query)
        print(f"Confidence: {result['confidence']:.2f}")
        print(f"Escalate: {result['escalate']}")
        print(f"Sources: {result['sources']}")
        print(f"Debug: {result['debug_info']}")
        
        # Only show preview if answer exists
        if result['answer']:
            preview = result['answer'][:200] + "..." if len(result['answer']) > 200 else result['answer']
            print(f"Answer preview: {preview}")
        print("-" * 30)
    
    print("\n✅ Query Handler testing completed!")