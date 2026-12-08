import json
import time
from datetime import datetime
from pathlib import Path

from sensei.paths import LOG_FILE

class ConversationLogger:
    """Logs conversations to JSONL format for later evaluation"""
    
    def __init__(self, log_file=LOG_FILE):
        self.log_file = Path(log_file)
        self.current_conversation = None
        self.conversation_start_time = None
    
    def start_conversation(self, conversation_id=None):
        """Start a new conversation"""
        if conversation_id is None:
            conversation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.current_conversation = {
            "conversation_id": conversation_id,
            "start_time": datetime.now().isoformat(),
            "turns": [],
            "tool_calls": []
        }
        self.conversation_start_time = time.time()
    
    def log_turn(self, role, message, tool_calls=None):
        """Log a conversation turn (user or assistant message)"""
        if self.current_conversation is None:
            raise ValueError("No active conversation. Call start_conversation() first.")
        
        turn = {
            "turn_number": len(self.current_conversation["turns"]) + 1,
            "role": role,
            "message": message,
            "timestamp": datetime.now().isoformat()
        }
        
        if tool_calls:
            turn["tool_calls"] = tool_calls
            self.current_conversation["tool_calls"].extend(tool_calls)
        
        self.current_conversation["turns"].append(turn)
    
    def end_conversation(self, user_rating=None, notes=None):
        """End and save the current conversation"""
        if self.current_conversation is None:
            raise ValueError("No active conversation to end.")
        
        duration = time.time() - self.conversation_start_time
        
        self.current_conversation["end_time"] = datetime.now().isoformat()
        self.current_conversation["duration_seconds"] = round(duration, 2)
        self.current_conversation["total_turns"] = len(self.current_conversation["turns"])
        
        if user_rating:
            self.current_conversation["user_rating"] = user_rating
        if notes:
            self.current_conversation["notes"] = notes
        
        # Append to JSONL file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_file, "a") as f:
            f.write(json.dumps(self.current_conversation) + "\n")
        
        conv_id = self.current_conversation["conversation_id"]
        self.current_conversation = None
        return conv_id
    
    def add_metadata(self, **kwargs):
        """Add arbitrary metadata to current conversation"""
        if self.current_conversation is None:
            raise ValueError("No active conversation.")
        
        if "metadata" not in self.current_conversation:
            self.current_conversation["metadata"] = {}
        
        self.current_conversation["metadata"].update(kwargs)


def load_conversations(log_file=LOG_FILE):
    """Load all logged conversations from JSONL file"""
    conversations = []
    log_path = Path(log_file)
    
    if not log_path.exists():
        return conversations
    
    with open(log_path, "r") as f:
        for line in f:
            if line.strip():
                conversations.append(json.loads(line))
    
    return conversations


def print_conversation_summary(conversation):
    """Pretty print a conversation summary"""
    print(f"\n{'='*70}")
    print(f"Conversation ID: {conversation['conversation_id']}")
    print(f"Start: {conversation['start_time']}")
    print(f"Duration: {conversation['duration_seconds']}s")
    print(f"Total turns: {conversation['total_turns']}")
    print(f"Tool calls: {len(conversation['tool_calls'])}")
    
    if "user_rating" in conversation:
        print(f"User rating: {conversation['user_rating']}/5")
    if "notes" in conversation:
        print(f"Notes: {conversation['notes']}")
    
    print(f"\nConversation:")
    for turn in conversation['turns']:
        role_emoji = "🎓" if turn['role'] == "user" else "🧘"
        print(f"\n{role_emoji} {turn['role'].upper()}: {turn['message'][:100]}{'...' if len(turn['message']) > 100 else ''}")
        
        if "tool_calls" in turn:
            for tool_call in turn['tool_calls']:
                print(f"   🔧 Tool: {tool_call['tool']} ({tool_call.get('args', {})})")
    
    print(f"{'='*70}\n")


if __name__ == "__main__":
    # Example usage
    logger = ConversationLogger()
    
    # Simulate a conversation
    logger.start_conversation()
    logger.log_turn("assistant", "Ah, young grasshopper, what interests spark your curiosity?")
    logger.log_turn("user", "I want to learn about AI and machine learning")
    logger.log_turn("assistant", "Excellent! Let me search for courses...", 
                   tool_calls=[{"tool": "find_courses", "args": {"query": "artificial intelligence"}}])
    logger.end_conversation(user_rating=5, notes="Good initial greeting, relevant recommendations")
    
    # Load and display
    conversations = load_conversations()
    for conv in conversations:
        print_conversation_summary(conv)
