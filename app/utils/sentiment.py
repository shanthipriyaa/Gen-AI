# app/utils/sentiment.py
"""
Simple Sentiment Analysis - No API Keys Required
"""

from transformers import pipeline
import re

class SentimentAnalyzer:
    def __init__(self):
        self.classifier = None
        self.frustration_keywords = [
            'frustrated', 'annoyed', 'angry', 'stupid', 'ridiculous', 
            'terrible', 'awful', 'hate', 'worst', 'useless'
        ]
    
    def _load_model(self):
        """Load sentiment model (downloads once)"""
        if self.classifier is None:
            print("Loading sentiment model...")
            self.classifier = pipeline("sentiment-analysis", 
                                     model="cardiffnlp/twitter-roberta-base-sentiment-latest")
        return self.classifier
    
    def analyze(self, text: str) -> dict:
        """Analyze sentiment of text"""
        classifier = self._load_model()
        result = classifier(text)[0]
        
        # Convert to simple positive/negative/neutral
        if result['label'] == 'LABEL_2':  # Positive
            sentiment = 'positive'
        elif result['label'] == 'LABEL_0':  # Negative
            sentiment = 'negative'
        else:  # Neutral
            sentiment = 'neutral'
        
        return {
            'sentiment': sentiment,
            'score': result['score'],
            'raw': result
        }
    
    def detect_frustration(self, text: str) -> bool:
        """Quick frustration detection"""
        text_lower = text.lower()
        
        # Check keywords
        keyword_found = any(keyword in text_lower for keyword in self.frustration_keywords)
        
        # Check sentiment
        sentiment = self.analyze(text)
        high_negative = sentiment['sentiment'] == 'negative' and sentiment['score'] > 0.8
        
        return keyword_found or high_negative
    
    def should_escalate(self, messages: list) -> bool:
        """Simple escalation logic"""
        if len(messages) < 3:
            return False
        
        # Check last 3 messages for frustration
        recent_frustrated = 0
        for msg in messages[-3:]:
            if self.detect_frustration(msg):
                recent_frustrated += 1
        
        return recent_frustrated >= 2

# Quick test
if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    
    tests = [
        "This is great!",
        "I'm so frustrated with this",
        "This is terrible and stupid",
        "Can you help me please?"
    ]
    
    for test in tests:
        result = analyzer.analyze(test)
        frustrated = analyzer.detect_frustration(test)
        print(f"'{test}' -> {result['sentiment']} ({result['score']:.2f}) | Frustrated: {frustrated}")