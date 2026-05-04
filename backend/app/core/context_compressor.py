"""
ContextCompressor class for the unified agent system

This class handles intelligent context compression, including:
- Analyzing conversation content to identify important information
- Applying different compression strategies based on content type
- Supporting different model context limits
- Providing compression quality assessment
"""

from typing import Dict, Any, List, Optional, Tuple
import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

# Download NLTK resources if needed
# nltk.download('punkt')
# nltk.download('stopwords')


class ContextCompressor:
    """Intelligent context compressor"""
    
    def __init__(self):
        """Initialize the context compressor"""
        self.stop_words = set(stopwords.words('english')) if 'stopwords' in dir(nltk.corpus) else set()
    
    def compress(self, history: List[Dict[str, Any]], model: str, provider: str, max_tokens: Optional[int] = None) -> List[Dict[str, Any]]:
        """Compress the context
        
        Args:
            history: The session history
            model: The model being used
            provider: The provider being used
            max_tokens: Optional maximum tokens limit
            
        Returns:
            Compressed session history
        """
        # Get model's context limit
        context_limit = self._get_model_context_limit(model, provider)
        if max_tokens:
            context_limit = min(context_limit, max_tokens)
        
        # Calculate current token count
        current_tokens = self._calculate_tokens(history)
        
        # If history is within limits, return as is
        if current_tokens <= context_limit * 0.8:  # 80% of limit to leave room for new content
            return history
        
        # Otherwise, compress the history
        return self._intelligent_compress(history, context_limit)
    
    def _get_model_context_limit(self, model: str, provider: str) -> int:
        """Get the context limit for a model
        
        Args:
            model: The model name
            provider: The provider name
            
        Returns:
            Context limit in tokens
        """
        # Model context limits
        context_limits = {
            # Anthropic models
            "claude-opus-4.6": 200000,
            "claude-sonnet-4.0": 200000,
            "claude-haiku-4.0": 200000,
            
            # OpenAI models
            "gpt-4o": 128000,
            "gpt-4-turbo": 128000,
            "gpt-3.5-turbo": 16000,
            
            # Google models
            "gemini-1.5-pro": 1000000,
            "gemini-1.5-flash": 1000000,
            
            # Mistral models
            "mistral-large-latest": 128000,
            "mistral-medium-latest": 32000,
        }
        
        return context_limits.get(model, 100000)
    
    def _calculate_tokens(self, history: List[Dict[str, Any]]) -> int:
        """Calculate the number of tokens in the history
        
        Args:
            history: The session history
            
        Returns:
            Estimated token count
        """
        total_tokens = 0
        for message in history:
            if "content" in message:
                content = str(message["content"])
                # More accurate token estimation
                total_tokens += len(content.split())  # Rough estimate
            if "tool_calls" in message:
                for tool_call in message["tool_calls"]:
                    total_tokens += len(str(tool_call).split())
        return total_tokens
    
    def _intelligent_compress(self, history: List[Dict[str, Any]], context_limit: int) -> List[Dict[str, Any]]:
        """Intelligently compress the history
        
        Args:
            history: The session history
            context_limit: The context limit
            
        Returns:
            Compressed session history
        """
        # Separate system messages (keep all)
        system_messages = [msg for msg in history if msg["role"] == "system"]
        conversation_messages = [msg for msg in history if msg["role"] != "system"]
        
        # Analyze conversation messages
        analyzed_messages = self._analyze_messages(conversation_messages)
        
        # Sort messages by importance
        sorted_messages = sorted(analyzed_messages, key=lambda x: x["importance"], reverse=True)
        
        # Build compressed history
        compressed_history = []
        current_tokens = self._calculate_tokens(system_messages)
        
        # Add system messages
        compressed_history.extend(system_messages)
        
        # Add most important conversation messages
        for msg in sorted_messages:
            msg_tokens = self._calculate_tokens([msg["message"]])
            if current_tokens + msg_tokens <= context_limit * 0.8:
                compressed_history.append(msg["message"])
                current_tokens += msg_tokens
            else:
                # Add a summary of remaining messages
                remaining_messages = [m["message"] for m in sorted_messages[sorted_messages.index(msg):]]
                summary = self._generate_summary(remaining_messages)
                compressed_history.append({
                    "role": "system",
                    "content": f"Previous conversation summary: {summary}"
                })
                break
        
        return compressed_history
    
    def _analyze_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Analyze messages to determine importance
        
        Args:
            messages: List of messages
            
        Returns:
            List of messages with importance scores
        """
        analyzed = []
        for msg in messages:
            importance = self._calculate_importance(msg)
            analyzed.append({
                "message": msg,
                "importance": importance
            })
        return analyzed
    
    def _calculate_importance(self, message: Dict[str, Any]) -> float:
        """Calculate the importance of a message
        
        Args:
            message: The message
            
        Returns:
            Importance score (0-1)
        """
        importance = 0.0
        
        # Role-based importance
        if message["role"] == "user":
            importance += 0.3  # User messages are more important
        
        # Content-based importance
        if "content" in message:
            content = str(message["content"])
            
            # Length-based importance (longer messages tend to be more important)
            length_score = min(len(content) / 1000, 1.0) * 0.2
            importance += length_score
            
            # Keyword-based importance
            keywords = ["important", "urgent", "need", "require", "must", "help", "problem", "issue"]
            for keyword in keywords:
                if keyword in content.lower():
                    importance += 0.1
            
            # Question-based importance
            if "?" in content:
                importance += 0.1
            
            # Command-based importance
            commands = ["do", "execute", "run", "create", "build", "fix", "debug"]
            for command in commands:
                if command in content.lower():
                    importance += 0.1
        
        # Tool call importance
        if "tool_calls" in message:
            importance += 0.2  # Tool calls are important
        
        # Cap importance at 1.0
        return min(importance, 1.0)
    
    def _generate_summary(self, messages: List[Dict[str, Any]]) -> str:
        """Generate a summary of messages
        
        Args:
            messages: List of messages to summarize
            
        Returns:
            Summary string
        """
        if not messages:
            return ""
        
        # Extract key information
        user_messages = [msg["content"] for msg in messages if msg["role"] == "user" and "content" in msg]
        assistant_messages = [msg["content"] for msg in messages if msg["role"] == "assistant" and "content" in msg]
        tool_calls = [msg["tool_calls"] for msg in messages if "tool_calls" in msg]
        
        summary_parts = []
        
        if user_messages:
            # Extract main topics from user messages
            topics = self._extract_topics(user_messages)
            if topics:
                summary_parts.append(f"User discussed: {', '.join(topics[:3])}")
            
            # Add last user message if it's a question
            last_user_msg = user_messages[-1]
            if "?" in last_user_msg:
                summary_parts.append(f"User asked: {last_user_msg[:150]}...")
        
        if assistant_messages:
            # Extract key points from assistant messages
            key_points = self._extract_key_points(assistant_messages)
            if key_points:
                summary_parts.append(f"Assistant provided: {', '.join(key_points[:3])}")
        
        if tool_calls:
            summary_parts.append(f"{len(tool_calls)} tool calls were made")
        
        if not summary_parts:
            return f"{len(messages)} messages were exchanged"
        
        return ". ".join(summary_parts)
    
    def _extract_topics(self, messages: List[str]) -> List[str]:
        """Extract topics from messages
        
        Args:
            messages: List of messages
            
        Returns:
            List of topics
        """
        # Simple topic extraction (in a real system, this would use NLP)
        topics = []
        for msg in messages:
            # Extract nouns and noun phrases
            words = word_tokenize(msg)
            nouns = [word for word in words if word.isalpha() and word not in self.stop_words and word[0].isupper()]
            topics.extend(nouns)
        
        # Return unique topics
        return list(set(topics[:10]))  # Limit to 10 topics
    
    def _extract_key_points(self, messages: List[str]) -> List[str]:
        """Extract key points from messages
        
        Args:
            messages: List of messages
            
        Returns:
            List of key points
        """
        # Simple key point extraction
        key_points = []
        for msg in messages:
            # Extract sentences
            sentences = sent_tokenize(msg)
            # Take the first sentence as a key point
            if sentences:
                key_points.append(sentences[0][:100])
        
        return key_points[:5]  # Limit to 5 key points
    
    def evaluate_compression(self, original: List[Dict[str, Any]], compressed: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate the compression quality
        
        Args:
            original: Original history
            compressed: Compressed history
            
        Returns:
            Compression evaluation
        """
        original_tokens = self._calculate_tokens(original)
        compressed_tokens = self._calculate_tokens(compressed)
        compression_ratio = compressed_tokens / original_tokens if original_tokens > 0 else 0
        
        # Calculate information retention (simplified)
        original_content = " ".join([str(msg.get("content", "")) for msg in original])
        compressed_content = " ".join([str(msg.get("content", "")) for msg in compressed])
        
        # Count common words
        original_words = set(original_content.lower().split())
        compressed_words = set(compressed_content.lower().split())
        common_words = original_words.intersection(compressed_words)
        retention_rate = len(common_words) / len(original_words) if original_words else 0
        
        return {
            "original_tokens": original_tokens,
            "compressed_tokens": compressed_tokens,
            "compression_ratio": compression_ratio,
            "retention_rate": retention_rate,
            "quality_score": (1 - compression_ratio) * 0.5 + retention_rate * 0.5  # 0-1 score
        }