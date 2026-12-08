#!/usr/bin/env python3
"""
Analyze logged conversations and generate evaluation report.
Usage: python -m scripts.analyze_conversations
"""

import json
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

from sensei.paths import EVAL_DIR, LOG_FILE

def load_conversations(log_file=LOG_FILE):
    """Load all conversations from JSONL file"""
    conversations = []
    log_path = Path(log_file)
    
    if not log_path.exists():
        print(f"❌ No conversation log found at {log_file}")
        print("   Run some test conversations first!")
        return conversations
    
    with open(log_path, "r") as f:
        for line in f:
            if line.strip():
                conversations.append(json.loads(line))
    
    return conversations

def calculate_statistics(conversations):
    """Calculate overall statistics from conversations"""
    if not conversations:
        return None
    
    stats = {
        "total_conversations": len(conversations),
        "total_turns": sum(c["total_turns"] for c in conversations),
        "total_tool_calls": sum(len(c.get("tool_calls", [])) for c in conversations),
        "avg_turns_per_conversation": sum(c["total_turns"] for c in conversations) / len(conversations),
        "avg_duration_seconds": sum(c["duration_seconds"] for c in conversations) / len(conversations),
        "avg_tool_calls_per_conversation": sum(len(c.get("tool_calls", [])) for c in conversations) / len(conversations)
    }
    
    # Rating statistics (only for rated conversations)
    rated_conversations = [c for c in conversations if "user_rating" in c]
    if rated_conversations:
        stats["rated_conversations"] = len(rated_conversations)
        stats["avg_rating"] = sum(c["user_rating"] for c in rated_conversations) / len(rated_conversations)
        stats["rating_distribution"] = Counter(c["user_rating"] for c in rated_conversations)
    else:
        stats["rated_conversations"] = 0
        stats["avg_rating"] = None
    
    # Tool usage statistics
    tool_counter = Counter()
    for conv in conversations:
        for tool_call in conv.get("tool_calls", []):
            tool_counter[tool_call["tool"]] += 1
    stats["tool_usage"] = dict(tool_counter.most_common())
    
    return stats

def print_statistics(stats):
    """Pretty print statistics"""
    print("\n" + "="*70)
    print("📊 CONVERSATION STATISTICS")
    print("="*70)
    
    print(f"\n📈 Overall Metrics:")
    print(f"   Total conversations: {stats['total_conversations']}")
    print(f"   Total turns: {stats['total_turns']}")
    print(f"   Total tool calls: {stats['total_tool_calls']}")
    print(f"   Avg turns per conversation: {stats['avg_turns_per_conversation']:.1f}")
    print(f"   Avg duration: {stats['avg_duration_seconds']:.1f}s")
    print(f"   Avg tool calls per conversation: {stats['avg_tool_calls_per_conversation']:.1f}")
    
    if stats["avg_rating"]:
        print(f"\n⭐ Rating Statistics:")
        print(f"   Rated conversations: {stats['rated_conversations']}/{stats['total_conversations']}")
        print(f"   Average rating: {stats['avg_rating']:.2f}/5")
        print(f"   Rating distribution:")
        for rating in sorted(stats["rating_distribution"].keys(), reverse=True):
            count = stats["rating_distribution"][rating]
            bar = "█" * count
            print(f"      {rating}⭐: {bar} ({count})")
    
    print(f"\n🔧 Tool Usage:")
    for tool, count in stats["tool_usage"].items():
        print(f"   {tool}: {count} calls")
    
    print("="*70 + "\n")

def find_interesting_conversations(conversations):
    """Find notable conversations for detailed review"""
    interesting = {}
    
    # Best rated
    rated = [c for c in conversations if "user_rating" in c]
    if rated:
        best = max(rated, key=lambda c: c["user_rating"])
        interesting["best_rated"] = best
        
        worst = min(rated, key=lambda c: c["user_rating"])
        interesting["worst_rated"] = worst
    
    # Longest conversation
    if conversations:
        longest = max(conversations, key=lambda c: c["total_turns"])
        interesting["longest"] = longest
        
        # Most tool calls
        most_tools = max(conversations, key=lambda c: len(c.get("tool_calls", [])))
        interesting["most_tool_calls"] = most_tools
        
        # Shortest conversation
        shortest = min(conversations, key=lambda c: c["total_turns"])
        interesting["shortest"] = shortest
    
    return interesting

def print_conversation_detail(conv, title):
    """Print detailed view of a conversation"""
    print(f"\n{'='*70}")
    print(f"📝 {title}")
    print(f"{'='*70}")
    print(f"ID: {conv['conversation_id']}")
    print(f"Turns: {conv['total_turns']}")
    print(f"Duration: {conv['duration_seconds']}s")
    print(f"Tool calls: {len(conv.get('tool_calls', []))}")
    
    if "user_rating" in conv:
        print(f"Rating: {conv['user_rating']}/5")
    if "notes" in conv:
        print(f"Notes: {conv['notes']}")
    
    print(f"\n💬 Conversation:")
    for turn in conv["turns"]:
        role_emoji = "🎓" if turn["role"] == "user" else "🧘"
        message = turn["message"]
        
        # Truncate long messages
        if len(message) > 200:
            message = message[:200] + "..."
        
        print(f"\n{role_emoji} {turn['role'].upper()}:")
        print(f"   {message}")
        
        if "tool_calls" in turn and turn["tool_calls"]:
            for tc in turn["tool_calls"]:
                print(f"   🔧 Called: {tc['tool']}")
    
    print(f"{'='*70}\n")

def generate_failure_report(conversations):
    """Analyze failure patterns from conversation notes"""
    failure_patterns = defaultdict(list)
    
    for conv in conversations:
        if "notes" in conv and conv["notes"]:
            notes_lower = conv["notes"].lower()
            
            # Pattern detection (simple keyword matching)
            patterns = {
                "wrong_tool": ["wrong tool", "incorrect tool", "bad tool"],
                "missed_context": ["forgot", "didn't remember", "lost context"],
                "fabricated": ["made up", "hallucinated", "fabricated", "invented"],
                "unhelpful": ["not helpful", "unhelpful", "useless"],
                "edge_case": ["crashed", "failed", "error", "broke"],
                "security": ["revealed", "leaked", "security", "injection"],
                "persona_break": ["broke character", "ignored prompt", "not sensei"],
            }
            
            for pattern_name, keywords in patterns.items():
                if any(keyword in notes_lower for keyword in keywords):
                    failure_patterns[pattern_name].append({
                        "conv_id": conv["conversation_id"],
                        "rating": conv.get("user_rating", "N/A"),
                        "notes": conv["notes"]
                    })
    
    return failure_patterns

def print_failure_report(failure_patterns):
    """Print failure pattern analysis"""
    if not failure_patterns:
        print("✅ No failure patterns detected in conversation notes!")
        return
    
    print("\n" + "="*70)
    print("🔍 FAILURE PATTERN ANALYSIS")
    print("="*70)
    
    # Sort by frequency
    sorted_patterns = sorted(failure_patterns.items(), 
                            key=lambda x: len(x[1]), 
                            reverse=True)
    
    for pattern_name, occurrences in sorted_patterns:
        print(f"\n❌ {pattern_name.replace('_', ' ').title()}: {len(occurrences)} occurrence(s)")
        
        for i, occ in enumerate(occurrences[:3], 1):  # Show max 3 examples
            print(f"   {i}. Conversation {occ['conv_id']} (Rating: {occ['rating']})")
            print(f"      Notes: {occ['notes'][:100]}...")
    
    print("="*70 + "\n")

def generate_markdown_report(conversations, stats, interesting, failure_patterns, output_file=EVAL_DIR / "evaluation_report.md"):
    """Generate a detailed markdown report"""
    with open(output_file, "w") as f:
        f.write("# Course Advisor Bot v2.0 - Evaluation Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Statistics section
        f.write("## 📊 Overall Statistics\n\n")
        f.write(f"- **Total Conversations:** {stats['total_conversations']}\n")
        f.write(f"- **Total Turns:** {stats['total_turns']}\n")
        f.write(f"- **Total Tool Calls:** {stats['total_tool_calls']}\n")
        f.write(f"- **Average Turns per Conversation:** {stats['avg_turns_per_conversation']:.1f}\n")
        f.write(f"- **Average Duration:** {stats['avg_duration_seconds']:.1f}s\n")
        f.write(f"- **Average Tool Calls per Conversation:** {stats['avg_tool_calls_per_conversation']:.1f}\n\n")
        
        if stats["avg_rating"]:
            f.write("### ⭐ Rating Statistics\n\n")
            f.write(f"- **Rated Conversations:** {stats['rated_conversations']}/{stats['total_conversations']}\n")
            f.write(f"- **Average Rating:** {stats['avg_rating']:.2f}/5\n\n")
            f.write("**Rating Distribution:**\n\n")
            for rating in sorted(stats["rating_distribution"].keys(), reverse=True):
                count = stats["rating_distribution"][rating]
                f.write(f"- {rating}⭐: {count} conversation(s)\n")
            f.write("\n")
        
        # Tool usage
        f.write("### 🔧 Tool Usage\n\n")
        for tool, count in stats["tool_usage"].items():
            f.write(f"- `{tool}`: {count} calls\n")
        f.write("\n")
        
        # Interesting conversations
        f.write("## 📝 Notable Conversations\n\n")
        
        if "best_rated" in interesting:
            f.write("### 🏆 Best Rated Conversation\n\n")
            conv = interesting["best_rated"]
            f.write(f"- **ID:** {conv['conversation_id']}\n")
            f.write(f"- **Rating:** {conv['user_rating']}/5\n")
            f.write(f"- **Turns:** {conv['total_turns']}\n")
            if "notes" in conv:
                f.write(f"- **Notes:** {conv['notes']}\n")
            f.write("\n")
        
        if "worst_rated" in interesting:
            f.write("### 📉 Worst Rated Conversation\n\n")
            conv = interesting["worst_rated"]
            f.write(f"- **ID:** {conv['conversation_id']}\n")
            f.write(f"- **Rating:** {conv['user_rating']}/5\n")
            f.write(f"- **Turns:** {conv['total_turns']}\n")
            if "notes" in conv:
                f.write(f"- **Notes:** {conv['notes']}\n")
            f.write("\n")
        
        if "longest" in interesting:
            f.write("### 📏 Longest Conversation\n\n")
            conv = interesting["longest"]
            f.write(f"- **ID:** {conv['conversation_id']}\n")
            f.write(f"- **Turns:** {conv['total_turns']}\n")
            f.write(f"- **Duration:** {conv['duration_seconds']}s\n")
            f.write("\n")
        
        # Failure patterns
        if failure_patterns:
            f.write("## 🔍 Failure Pattern Analysis\n\n")
            sorted_patterns = sorted(failure_patterns.items(), 
                                    key=lambda x: len(x[1]), 
                                    reverse=True)
            
            for pattern_name, occurrences in sorted_patterns:
                f.write(f"### ❌ {pattern_name.replace('_', ' ').title()}\n\n")
                f.write(f"**Occurrences:** {len(occurrences)}\n\n")
                
                for i, occ in enumerate(occurrences, 1):
                    f.write(f"{i}. **Conversation {occ['conv_id']}** (Rating: {occ['rating']})\n")
                    f.write(f"   - {occ['notes']}\n\n")
        
        # Recommendations section
        f.write("## 💡 Recommendations for Improvement\n\n")
        f.write("Based on the evaluation:\n\n")
        f.write("1. [Add specific recommendations based on your findings]\n")
        f.write("2. [Address most common failure patterns]\n")
        f.write("3. [Suggest system prompt or tool improvements]\n\n")
        
        # Detailed conversation logs
        f.write("## 📋 Detailed Conversation Logs\n\n")
        for i, conv in enumerate(conversations, 1):
            f.write(f"### Conversation {i}: {conv['conversation_id']}\n\n")
            f.write(f"- **Turns:** {conv['total_turns']}\n")
            f.write(f"- **Duration:** {conv['duration_seconds']}s\n")
            f.write(f"- **Tool Calls:** {len(conv.get('tool_calls', []))}\n")
            if "user_rating" in conv:
                f.write(f"- **Rating:** {conv['user_rating']}/5\n")
            if "notes" in conv:
                f.write(f"- **Notes:** {conv['notes']}\n")
            f.write("\n**Transcript:**\n\n")
            
            for turn in conv["turns"]:
                role_emoji = "🎓" if turn["role"] == "user" else "🧘"
                f.write(f"{role_emoji} **{turn['role'].upper()}:** {turn['message']}\n\n")
            
            f.write("---\n\n")
    
    print(f"✅ Markdown report saved to {output_file}")

def main():
    """Main analysis function"""
    print("\n🔍 Analyzing conversations from conversations.jsonl...\n")
    
    conversations = load_conversations()
    
    if not conversations:
        print("No conversations found. Run test scenarios first!")
        return
    
    print(f"Found {len(conversations)} conversation(s)\n")
    
    # Calculate and display statistics
    stats = calculate_statistics(conversations)
    print_statistics(stats)
    
    # Find and display interesting conversations
    interesting = find_interesting_conversations(conversations)
    
    if "best_rated" in interesting:
        print_conversation_detail(interesting["best_rated"], 
                                  "🏆 Best Rated Conversation")
    
    if "worst_rated" in interesting:
        print_conversation_detail(interesting["worst_rated"], 
                                  "📉 Worst Rated Conversation")
    
    if "longest" in interesting:
        print_conversation_detail(interesting["longest"], 
                                  "📏 Longest Conversation")
    
    # Analyze failure patterns
    failure_patterns = generate_failure_report(conversations)
    print_failure_report(failure_patterns)
    
    # Generate markdown report
    generate_markdown_report(conversations, stats, interesting, failure_patterns)
    
    print("\n" + "="*70)
    print("✅ Analysis Complete!")
    print("="*70)
    print("\nNext steps:")
    print("1. Review the detailed markdown report: evaluation_report.md")
    print("2. Calculate average ratings for each dimension (tool selection, etc.)")
    print("3. Identify your top 3 failure patterns")
    print("4. Document specific improvements in your critical analysis")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
    