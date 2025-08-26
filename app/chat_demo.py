import sys
import os
import streamlit as st
from typing import Dict, Any

# Add the parent directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import our fixed modules
from utils.kb_preparation import KBPreparation
from utils.query_handler import QueryHandler, EnhancedQueryHandler
from utils.escalation import EscalationManager

class FixedAIAgent:
    """AI Agent with improved document processing and smarter escalation"""

    def __init__(self):
        self.kb_prep = KBPreparation()
        self.query_handler = EnhancedQueryHandler()  # Use the enhanced version
        self.escalation_manager = EscalationManager()
        self.session_errors = 0

    def process_document(self, file_path: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """Process and add document to knowledge base"""
        return self.kb_prep.add_document_to_kb(file_path, metadata)

    def get_kb_stats(self) -> Dict[str, Any]:
        """Get knowledge base statistics"""
        return self.kb_prep.get_kb_stats()

    def chat(self, query: str, user_id: str = "anonymous") -> Dict[str, Any]:
        """Main chat function with improved logic"""

        try:
            # Get answer from knowledge base
            result = self.query_handler.answer_query(query)

            # Check if escalation is needed
            escalation_check = self.escalation_manager.should_escalate(
                query=query,
                confidence=result['confidence'],
                error_count=self.session_errors
            )

            # Prepare response
            response = {
                "query": query,
                "answer": result['answer'],
                "confidence": result['confidence'],
                "sources": result['sources'],
                "escalate": escalation_check['escalate'],
                "escalation_reason": escalation_check.get('reason'),
                "debug_info": result.get('debug_info', {})
            }

            if escalation_check['escalate']:
                ticket = self.escalation_manager.create_escalation_ticket(
                    query=query,
                    user_id=user_id,
                    reason=escalation_check['reason'],
                    priority=escalation_check['priority']
                )
                response["escalation_ticket"] = ticket
                response["escalation_message"] = self.escalation_manager.get_escalation_message(
                    escalation_check['priority']
                )

            self.session_errors = 0  # Reset error count on success
            return response

        except Exception as e:
            self.session_errors += 1
            return {
                "query": query,
                "answer": f"I'm sorry, I encountered an error processing your request: {str(e)}",
                "confidence": 0.0,
                "sources": [],
                "escalate": True,
                "escalation_reason": "Technical error",
                "error": str(e)
            }

# Streamlit Web Interface
def main():
    st.set_page_config(
        page_title="🤖 Fixed AI Agent Chatbot",
        page_icon="🤖",
        layout="wide"
    )

    st.title("🤖 Fixed AI Agent Chatbot")
    st.markdown("### Improved document processing and smarter escalation")

    # Initialize AI agent
    if 'ai_agent' not in st.session_state:
        st.session_state.ai_agent = FixedAIAgent()
        st.session_state.chat_history = []

    # Sidebar for Knowledge Base Management
    st.sidebar.header("📁 Knowledge Base Management")

    # Document upload
    uploaded_file = st.sidebar.file_uploader(
        "Upload Document",
        type=['txt', 'pdf', 'docx'],
        help="Upload documents to improve AI responses"
    )

    if uploaded_file is not None:
        upload_dir = "./data"
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("Processing document..."):
            result = st.session_state.ai_agent.process_document(file_path, {"uploaded_by": "user", "filename": uploaded_file.name})

        if result["status"] == "success":
            st.sidebar.success(f"✅ Added {result['chunks_added']} chunks from {uploaded_file.name}")
        else:
            st.sidebar.error(f"❌ Error: {result['message']}")

    # Knowledge base statistics
    kb_stats = st.session_state.ai_agent.get_kb_stats()
    st.sidebar.metric("Documents in KB", kb_stats['total_documents'])
    st.sidebar.metric("Total Chunks", kb_stats['total_chunks'])

    if kb_stats['sources']:
        with st.sidebar.expander("📊 Detailed Stats"):
            for source, info in kb_stats['sources'].items():
                st.write(f"**{source}**: {info['chunks']} chunks")

    # Main chat interface
    st.header("💬 Chat Interface")

    # Chat input
    user_query = st.text_input(
        "Ask me anything about the uploaded documents:",
        placeholder="e.g., What are my projects? Tell me about my experience.",
        key="chat_input"
    )

    if st.button("Send", type="primary") and user_query:
        with st.spinner("Thinking..."):
            response = st.session_state.ai_agent.chat(user_query)

        st.session_state.chat_history.append({
            "query": user_query,
            "response": response
        })

    # Display chat history
    if st.session_state.chat_history:
        st.subheader("Chat History")

        for chat in reversed(st.session_state.chat_history[-5:]):  # Show last 5
            with st.container():
                st.write(f"**You:** {chat['query']}")

                response = chat['response']
                col_a, col_b, col_c = st.columns([1, 1, 2])

                with col_a:
                    confidence_color = "green" if response['confidence'] > 0.6 else "orange" if response['confidence'] > 0.3 else "red"
                    st.markdown(f"**Confidence:** :{confidence_color}[{response['confidence']:.2f}]")

                with col_b:
                    if response['escalate']:
                        st.markdown("🚨 **Escalated**")
                    else:
                        st.markdown("✅ **AI Handled**")

                with col_c:
                    if response['sources']:
                        st.write(f"**Sources:** {', '.join(response['sources'])}")

                st.write(f"**AI:** {response['answer']}")

                if response['escalate'] and 'escalation_message' in response:
                    st.warning(f"⚠️ {response['escalation_message']}")

                st.divider()

    # Footer with improvements
    st.markdown("---")
    st.markdown("""
    ### 🔧 **Key Fixes Applied:**
    - **Confidence threshold lowered** from 0.6 to 0.25 (less aggressive escalation)
    - **More chunks retrieved** (8-10 instead of 3) for better context
    - **Smart chunking** with overlap to preserve context
    - **Enhanced query processing** with multiple search strategies
    - **Better document support** (PDF, DOCX, TXT)
    - **Comprehensive debugging** information
    """)

if __name__ == "__main__":
    main()