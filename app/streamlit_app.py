"""
Streamlit Chat Interface with Escalation Support
"""

import streamlit as st
import os
from utils.query_handler import QueryHandler
from utils.kb_preparation import KBPreparation
from utils.escalation import EscalationManager, check_escalation
import datetime

# Page configuration
st.set_page_config(
    page_title="AI Agent Debrief Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'query_handler' not in st.session_state:
    st.session_state.query_handler = QueryHandler()

if 'kb_prep' not in st.session_state:
    st.session_state.kb_prep = KBPreparation()

if 'escalation_manager' not in st.session_state:
    st.session_state.escalation_manager = EscalationManager()

if 'error_count' not in st.session_state:
    st.session_state.error_count = 0

if 'escalation_tickets' not in st.session_state:
    st.session_state.escalation_tickets = []

# Sidebar for controls
with st.sidebar:
    st.title("🤖 AI Agent Controls")
    
    # File upload section
    st.header("📄 Document Management")
    uploaded_file = st.file_uploader(
        "Upload documents to knowledge base",
        type=['txt', 'pdf', 'docx', 'md'],
        help="Upload documents to enhance the chatbot's knowledge"
    )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Add to knowledge base
        result = st.session_state.kb_prep.add_document_to_kb(temp_path)
        st.success(f"Document processed: {result}")
        
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
    
    # KB Stats
    if st.button("📊 Show KB Stats"):
        stats = st.session_state.kb_prep.get_kb_stats()
        st.info(f"Knowledge Base Stats: {stats}")
    
    # Escalation Controls
    st.header("🚨 Escalation Center")
    
    # Manual escalation button
    if st.button("🙋‍♂️ Request Human Agent"):
        st.session_state.manual_escalation = True
    
    # Show escalation tickets
    if st.session_state.escalation_tickets:
        st.subheader("📋 Active Tickets")
        for ticket in st.session_state.escalation_tickets[-3:]:  # Show last 3
            with st.expander(f"Ticket: {ticket['ticket_id'][-8:]}"):
                st.write(f"**Priority:** {ticket['priority']}")
                st.write(f"**Reason:** {ticket['reason']}")
                st.write(f"**Query:** {ticket['query'][:50]}...")
                st.write(f"**Created:** {ticket['created_at'][:16]}")
    
    # Clear chat button
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.error_count = 0
        st.rerun()

# Main chat interface
st.title("🤖 AI Agent Debrief Chatbot")
st.markdown("Ask questions about your documents or type **'human'** to request human assistance")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show additional info for assistant messages
        if message["role"] == "assistant" and "metadata" in message:
            metadata = message["metadata"]
            if metadata.get("sources"):
                st.caption(f"📚 Sources: {', '.join(metadata['sources'])}")
            if metadata.get("confidence") is not None:
                st.caption(f"🎯 Confidence: {metadata['confidence']:.1%}")
            if metadata.get("escalated"):
                st.warning(f"🚨 Escalated: {metadata['escalation_reason']}")

# Handle manual escalation from sidebar
if hasattr(st.session_state, 'manual_escalation') and st.session_state.manual_escalation:
    with st.chat_message("user"):
        st.markdown("I want to speak to a human agent")
    st.session_state.messages.append({"role": "user", "content": "I want to speak to a human agent"})
    
    # Handle the escalation
    escalation_check = {
        'escalate': True,
        'reason': 'User explicitly requested human agent',
        'priority': 2,
        'timestamp': datetime.datetime.now().isoformat()
    }
    
    # Create ticket
    ticket = st.session_state.escalation_manager.create_escalation_ticket(
        "Manual escalation request",
        "streamlit_user",
        escalation_check['reason'],
        escalation_check['priority']
    )
    st.session_state.escalation_tickets.append(ticket)
    
    # Response message
    escalation_msg = f"""🚨 **Human Agent Requested**

📋 **Ticket ID:** {ticket['ticket_id']}
🔔 **Reason:** {escalation_check['reason']}
⚡ **Priority:** Medium
📞 A human agent will be notified and will assist you shortly.

💡 In the meantime, I can still try to help you with other questions!"""
    
    with st.chat_message("assistant"):
        st.markdown(escalation_msg)
    
    st.session_state.messages.append({
        "role": "assistant", 
        "content": escalation_msg,
        "metadata": {"escalated": True, "escalation_reason": escalation_check['reason']}
    })
    
    # Reset the flag
    st.session_state.manual_escalation = False
    st.rerun()

# Chat input
if prompt := st.chat_input("Type your message here..."):
    # Add user message to chat
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Handle special commands
    if prompt.lower() in ['human', 'agent', 'escalate', 'help me with an agent']:
        escalation_check = {
            'escalate': True,
            'reason': 'User explicitly requested human agent',
            'priority': 2,
            'timestamp': datetime.datetime.now().isoformat()
        }
        
        # Create ticket
        ticket = st.session_state.escalation_manager.create_escalation_ticket(
            prompt,
            "streamlit_user",
            escalation_check['reason'],
            escalation_check['priority']
        )
        st.session_state.escalation_tickets.append(ticket)
        
        escalation_msg = f"""🚨 **Connecting you with a human agent**

📋 **Ticket Created:** {ticket['ticket_id']}
📞 A human agent will assist you shortly.

💡 Feel free to continue asking questions while you wait!"""
        
        with st.chat_message("assistant"):
            st.markdown(escalation_msg)
        
        st.session_state.messages.append({
            "role": "assistant", 
            "content": escalation_msg,
            "metadata": {"escalated": True, "escalation_reason": escalation_check['reason']}
        })
        
    else:
        # Process regular query
        try:
            with st.chat_message("assistant"):
                # Show thinking spinner
                with st.spinner("Thinking..."):
                    result = st.session_state.query_handler.answer_query(prompt)
                
                confidence = result.get('confidence', 0.0)
                answer = result.get('answer', 'Sorry, I could not process your query.')
                sources = result.get('sources', [])
                
                # Check for escalation
                escalation_check = st.session_state.escalation_manager.should_escalate(
                    prompt,
                    confidence=confidence,
                    error_count=st.session_state.error_count
                )
                
                # Handle escalation if needed
                escalated = False
                escalation_reason = None
                
                if escalation_check['escalate']:
                    escalated = True
                    escalation_reason = escalation_check['reason']
                    
                    # Create ticket
                    ticket = st.session_state.escalation_manager.create_escalation_ticket(
                        prompt,
                        "streamlit_user",
                        escalation_check['reason'],
                        escalation_check['priority']
                    )
                    st.session_state.escalation_tickets.append(ticket)
                    
                    # Show escalation warning
                    priority_text = {1: "Low", 2: "Medium", 3: "High", 4: "Urgent"}
                    st.warning(f"""🚨 **Escalation Triggered**
                    
📋 Ticket: {ticket['ticket_id']}
🔔 Reason: {escalation_check['reason']}
⚡ Priority: {priority_text.get(escalation_check['priority'], 'Medium')}
📞 Human agent will be notified

💡 Here's my best attempt at answering your question:""")
                
                # Display the answer
                st.markdown(answer)
                
                # Update error count
                if confidence > 0.7:
                    st.session_state.error_count = 0
                elif confidence < 0.3:
                    st.session_state.error_count += 1
                
                # Store message with metadata
                metadata = {
                    "confidence": confidence,
                    "sources": sources,
                    "escalated": escalated,
                    "escalation_reason": escalation_reason
                }
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "metadata": metadata
                })
                
        except Exception as e:
            st.session_state.error_count += 1
            
            error_message = f"❌ Error: {str(e)}"
            
            # Check for escalation due to errors
            if st.session_state.error_count >= 3:
                escalation_check = st.session_state.escalation_manager.should_escalate(
                    prompt,
                    error_count=st.session_state.error_count
                )
                
                if escalation_check['escalate']:
                    ticket = st.session_state.escalation_manager.create_escalation_ticket(
                        prompt,
                        "streamlit_user",
                        "Repeated technical errors",
                        3
                    )
                    st.session_state.escalation_tickets.append(ticket)
                    
                    error_message = f"""❌ **Technical Issues Detected**

🚨 Due to repeated errors, this has been escalated to a human agent.
📋 **Ticket:** {ticket['ticket_id']}
📞 **Support will contact you shortly.**

**Error Details:** {str(e)}"""
            
            with st.chat_message("assistant"):
                st.markdown(error_message)
            
            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
                "metadata": {"error": True}
            })

# Footer
st.markdown("---")
st.markdown("💡 **Tips:** Upload documents to improve responses • Type 'human' to request assistance • Use the sidebar for controls")