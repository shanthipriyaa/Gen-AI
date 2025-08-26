# escalation.py - FIXED VERSION
"""
FIXED Escalation module - Less aggressive, better thresholds
"""

import json
import datetime
from enum import Enum
from typing import Dict, Any, Optional

class EscalationReason(Enum):
    """Enumeration of possible escalation reasons"""
    COMPLEXITY_HIGH = "Query too complex for AI"
    CONFIDENCE_LOW = "AI confidence below threshold"
    USER_REQUEST = "User explicitly requested human agent"
    ERROR_REPEATED = "Repeated errors in AI responses"
    SENSITIVE_TOPIC = "Sensitive or critical topic detected"
    TECHNICAL_ISSUE = "Technical issue requiring human intervention"

class EscalationPriority(Enum):
    """Priority levels for escalation"""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    URGENT = 4

class EscalationManager:
    """FIXED Escalation Manager - Less aggressive thresholds"""
    
    def __init__(self):
        # FIXED: Much lower threshold - only escalate when really needed
        self.escalation_threshold = 0.25  # Changed from 0.6 to 0.25
        self.max_error_count = 5  # Changed from 3 to 5
        
        # More specific sensitive keywords
        self.sensitive_keywords = [
            'emergency', 'urgent help', 'critical issue', 'legal advice', 'medical emergency',
            'serious complaint', 'lawsuit', 'discrimination', 'harassment'
        ]
        
        # Keywords that definitely need human help
        self.human_request_keywords = [
            'human agent', 'speak to human', 'transfer to agent', 'talk to person',
            'human representative', 'customer service rep', 'live agent'
        ]
    
    def should_escalate(self, query: str, confidence: float = 1.0, 
                       error_count: int = 0, user_requested: bool = False) -> Dict[str, Any]:
        """
        FIXED: Less aggressive escalation logic
        """
        
        escalation_needed = False
        reason = None
        priority = EscalationPriority.LOW
        query_lower = query.lower()
        
        # Check for explicit human agent request
        if user_requested or any(phrase in query_lower for phrase in self.human_request_keywords):
            escalation_needed = True
            reason = EscalationReason.USER_REQUEST
            priority = EscalationPriority.MEDIUM
        
        # FIXED: Much stricter confidence threshold
        elif confidence < self.escalation_threshold:
            escalation_needed = True
            reason = EscalationReason.CONFIDENCE_LOW
            priority = EscalationPriority.LOW
        
        # Check error count (more lenient)
        elif error_count >= self.max_error_count:
            escalation_needed = True
            reason = EscalationReason.ERROR_REPEATED
            priority = EscalationPriority.HIGH
        
        # More specific sensitive topic detection
        elif any(keyword in query_lower for keyword in self.sensitive_keywords):
            escalation_needed = True
            reason = EscalationReason.SENSITIVE_TOPIC
            priority = EscalationPriority.HIGH
        
        # FIXED: Much higher complexity threshold
        elif len(query.split()) > 100 or query.count('?') > 5:  # Changed from 50 words to 100
            escalation_needed = True
            reason = EscalationReason.COMPLEXITY_HIGH
            priority = EscalationPriority.MEDIUM
        
        return {
            "escalate": escalation_needed,
            "reason": reason.value if reason else None,
            "priority": priority.value if escalation_needed else None,
            "timestamp": datetime.datetime.now().isoformat(),
            "confidence": confidence,
            "query_length": len(query.split())
        }
    
    def create_escalation_ticket(self, query: str, user_id: str = "anonymous",
                                reason: str = "", priority: int = 1) -> Dict[str, Any]:
        """Create an escalation ticket for human agent"""
        
        ticket_id = f"ESC_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        ticket = {
            "ticket_id": ticket_id,
            "user_id": user_id,
            "query": query,
            "reason": reason,
            "priority": priority,
            "status": "pending",
            "created_at": datetime.datetime.now().isoformat(),
            "agent_assigned": None,
            "resolution": None
        }
        
        # Log the escalation
        self.log_escalation(ticket)
        return ticket
    
    def log_escalation(self, ticket: Dict[str, Any]):
        """Log escalation ticket"""
        try:
            with open("escalation_log.json", "a") as f:
                f.write(json.dumps(ticket) + "\n")
        except Exception as e:
            print(f"Error logging escalation: {e}")
    
    def get_escalation_message(self, priority: int) -> str:
        """Get user-friendly escalation message"""
        messages = {
            1: "If you need more detailed help, I can connect you with a human agent.",
            2: "Let me transfer you to a human agent for more personalized assistance.",
            3: "This requires specialized attention. Connecting you with an agent now.",
            4: "This is urgent. Please hold while I connect you with an agent immediately."
        }
        return messages.get(priority, messages[1])

# FIXED convenience function with better defaults
def check_escalation(query: str, confidence: float = 1.0) -> Dict[str, Any]:
    """
    FIXED convenience function - less aggressive escalation
    """
    escalation_manager = EscalationManager()
    return escalation_manager.should_escalate(query, confidence)

# Test the FIXED escalation logic
if __name__ == "__main__":
    escalation_manager = EscalationManager()
    
    # Test cases with more realistic scenarios
    test_cases = [
        ("Hello, how are you?", 0.9),
        ("What are my projects?", 0.4),  # This should NOT escalate now
        ("Tell me about my experience", 0.3),  # This should NOT escalate now
        ("Show me my skills and education", 0.2),  # This should NOT escalate now
        ("I need to speak to a human agent", 0.8),  # This SHOULD escalate
        ("Emergency! Medical issue!", 0.7),  # This SHOULD escalate
        ("Can you help me with my account?", 0.15),  # This SHOULD escalate (very low confidence)
    ]
    
    print("Testing FIXED Escalation Logic:")
    print("=" * 60)
    
    for query, confidence in test_cases:
        result = escalation_manager.should_escalate(query, confidence)
        
        print(f"\nQuery: {query}")
        print(f"Confidence: {confidence}")
        print(f"🚨 Escalate: {result['escalate']}")
        
        if result['escalate']:
            print(f"   Reason: {result['reason']}")
            print(f"   Priority: {result['priority']}")
            print(f"   Message: {escalation_manager.get_escalation_message(result['priority'])}")
        else:
            print("   ✅ AI can handle this query")
        
        print("-" * 40)
    
    print(f"\n✅ FIXED Escalation Settings:")
    print(f"   - Confidence threshold: {escalation_manager.escalation_threshold} (was 0.6)")
    print(f"   - Max error count: {escalation_manager.max_error_count} (was 3)")
    print(f"   - Complexity threshold: 100 words (was 50)")
    print(f"   - More specific sensitive keyword detection")