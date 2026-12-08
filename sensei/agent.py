import asyncio
import json
import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from sensei.conversation_logger import ConversationLogger

# MCP server configuration
server_params = StdioServerParameters(
    command="uv",
    args=["run", "python", "-m", "sensei.mcp_service"],
)

# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "gemma3:1b-it-qat"

# Initialize conversation logger
logger = ConversationLogger()

# Configuration
DEBUG_MODE = False  # Set to True to see what the model receives

class SmartOllamaAgent:
    """Ollama agent that automatically calls tools based on user intent"""
    
    def __init__(self, model_name: str, mcp_session: ClientSession):
        self.model_name = model_name
        self.mcp_session = mcp_session
        self.conversation_history = []
        self.last_search_results = []
    
    async def load_tools(self):
        """Load tools from MCP server"""
        print("🔧 Connecting to Course Advisor MCP service...")
        tool_list = await self.mcp_session.list_tools()
        for tool in tool_list.tools:
            print(f"   ✓ Registered tool: {tool.name}")
    
    async def call_tool(self, tool_name: str, arguments: dict) -> dict:
        """Execute a tool call via MCP and return parsed JSON"""
        # Log tool call
        if logger.current_conversation:
            logger.current_conversation["tool_calls"].append({
                "tool": tool_name,
                "args": arguments
            })
        
        result = await self.mcp_session.call_tool(tool_name, arguments=arguments)
        result_text = result.content[0].text if result.content else "{}"
        
        try:
            return json.loads(result_text)
        except:
            return {"error": "Could not parse tool result", "raw": result_text}
    
    def detect_intent(self, user_message: str) -> dict:
        """Detect what the user wants and which tool to call"""
        message_lower = user_message.lower()
        
        # Check if asking for more details about a specific course
        if any(word in message_lower for word in ["tell me more", "more about", "details about", "what time", "when does", "who teaches", "where is"]):
            # If they mention a specific section in the message
            import re
            section_pattern = r'\b[A-Z]{2,4}\s+\d{3}[A-Z]?-[A-Z0-9]+\b'
            matches = re.findall(section_pattern, user_message.upper())
            if matches:
                return {"action": "get_details", "section_name": matches[0]}
        
        # Check if this is a follow-up question (short response)
        if len(user_message.split()) < 5:
            return {"action": "chat"}  # Just continue conversation
        
        # Check for department-specific request
        departments = ["CS", "MATH", "ENGL", "CHEM", "DATA", "PHYS", "BIO", "PSYCH", "HIST", "PHIL"]
        for dept in departments:
            if dept.lower() in message_lower or f"{dept} " in message_lower:
                if "all" in message_lower or "list" in message_lower or "what" in message_lower:
                    return {"action": "list_department", "department": dept}
        
        # Check if they're answering a question (don't search immediately)
        conversation_starters = ["i want", "i'm interested", "show me", "find me", "recommend"]
        is_initial_query = any(starter in message_lower for starter in conversation_starters)
        
        # Only search if it's an initial query or they've been asked 2+ questions
        turns_in_conversation = len(self.conversation_history) // 2  # Rough estimate
        
        if is_initial_query and turns_in_conversation < 3:
            # Early in conversation - ask questions instead of searching
            return {"action": "chat"}
        
        # After 3+ turns or explicit search request, do the search
        # Extract keywords (remove common filler words)
        filler_words = {"i", "want", "to", "learn", "about", "interested", "in", "take", "course", "class", "classes", "courses", "a", "an", "the", "some", "show", "me", "find", "like", "would", "love", "really"}
        keywords = [word for word in message_lower.split() if word not in filler_words and len(word) > 2]
        
        if keywords and turns_in_conversation >= 3:
            return {"action": "search_courses", "query": " ".join(keywords)}
        
        return {"action": "chat"}  # Default to continuing conversation
    
    async def chat(self, user_message: str, system_prompt: str = None) -> str:
        """Send a message and get response with automatic tool calling"""
        
        # Add user message to history
        if user_message:
            self.conversation_history.append({
                "role": "user",
                "content": user_message
            })
        
        # Detect intent and call appropriate tool
        intent = self.detect_intent(user_message) if user_message else {"action": "chat"}
        tool_context = ""
        
        if intent["action"] == "get_details":
            # Get specific section details
            section_name = intent["section_name"]
            details = await self.call_tool("get_section_details", {"section_name": section_name})
            
            if "error" not in details:
                tool_context = f"\n\n--- SECTION DETAILS FOR {section_name} ---\n"
                tool_context += f"Title: {details.get('title', 'N/A')}\n"
                tool_context += f"Meeting Times: {details.get('meeting_patterns', 'N/A')}\n"
                tool_context += f"Location: {details.get('location', 'N/A')}\n"
                tool_context += f"Instructor: Information not available\n"
                tool_context += f"Hours: {details.get('hours', 'N/A')}\n"
                tool_context += f"Status: {details.get('status', 'N/A')}\n"
                tool_context += f"Capacity: {details.get('enrolled_capacity', 'N/A')}\n"
                tool_context += "--- END DETAILS ---\n\nShare these details with the student."
            else:
                tool_context = f"\n\n--- Could not find details for {section_name} ---\n"
        
        elif intent["action"] == "search_courses":
            # Automatically search for courses
            query = intent["query"]
            if DEBUG_MODE:
                print(f"\n[DEBUG] Calling find_courses with query: '{query}'\n")
            
            search_results = await self.call_tool("find_courses", {"query": query})
            
            if DEBUG_MODE:
                print(f"\n[DEBUG] Raw search results: {json.dumps(search_results, indent=2)[:1000]}\n")
            
            if "results" in search_results and search_results["results"]:
                self.last_search_results = search_results["results"][:5]  # Keep top 5
                
                if DEBUG_MODE:
                    print(f"\n[DEBUG] Found {len(self.last_search_results)} courses\n")
                
                # Format results for the model - be VERY explicit
                course_list = []
                for i, course in enumerate(self.last_search_results, 1):
                    course_list.append(
                        f"{i}. SECTION: {course['section_name']} | TITLE: {course['title']}\n"
                        f"   DESCRIPTION: {course['description_preview']}"
                    )
                
                tool_context = (
                    f"\n\n========== COURSE DATABASE RESULTS ==========\n"
                    f"Search query: '{query}'\n"
                    f"Found {len(self.last_search_results)} matching courses in the database.\n\n"
                    + "\n\n".join(course_list) + 
                    f"\n========== END DATABASE RESULTS ==========\n\n"
                    f"CRITICAL INSTRUCTION: You MUST present courses EXACTLY as listed above. "
                    f"Copy the SECTION names and TITLES word-for-word. "
                    f"Do NOT invent or modify course names, numbers, or descriptions. "
                    f"Only recommend 2-3 courses from this list."
                )
                if DEBUG_MODE:
                    print(f"\n[DEBUG] Tool context being sent to model:\n{tool_context}\n")
            else:
                if DEBUG_MODE:
                    print(f"\n[DEBUG] No results found in search_results\n")
                tool_context = f"\n\n--- NO COURSES FOUND ---\nSearch for '{query}' returned no results. Ask the student to try different keywords.\n---"
        
        elif intent["action"] == "list_department":
            dept = intent["department"]
            dept_results = await self.call_tool("find_sections_by_department", {"department": dept})
            
            if "sections" in dept_results and dept_results["sections"]:
                sections = dept_results["sections"][:10]  # Limit to 10
                section_list = [f"- {s['section_name']}: {s['title']}" for s in sections]
                tool_context = f"\n\n--- {dept} DEPARTMENT COURSES ---\n" + "\n".join(section_list) + f"\n\nShowing {len(sections)} of {dept_results['total_sections']} total sections.\n---"
            else:
                tool_context = f"\n\n--- No courses found in {dept} department ---\n"
        
        # Build full prompt
        full_prompt = user_message
        if tool_context:
            full_prompt = tool_context + "\n\n" + user_message
        
        # Prepare messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        # Add conversation history (last 10 messages)
        messages.extend(self.conversation_history[-10:])
        
        # If we have tool context, update the last user message
        if tool_context and messages:
            messages[-1] = {"role": "user", "content": full_prompt}
        
        # Make request to Ollama
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                OLLAMA_URL,
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "stream": False,
                    "temperature": 0.7
                }
            )
            
            if response.status_code != 200:
                error_text = response.text
                return f"Error: Ollama API failed - {error_text[:200]}"
            
            result = response.json()
            assistant_content = result.get("message", {}).get("content", "")
            
            # Add to history
            self.conversation_history.append({
                "role": "assistant",
                "content": assistant_content
            })
            
            return assistant_content

async def main():
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            
            # Create agent
            agent = SmartOllamaAgent(OLLAMA_MODEL, session)
            await agent.load_tools()

            print("\n" + "=" * 70)
            print("🧘 WELCOME TO THE CALVIN UNIVERSITY COURSE ADVISOR")
            print("=" * 70)
            print("\nYou are about to consult with a wise sensei who will guide you")
            print("in your academic journey at Calvin University.")
            print("\nType your messages to begin the conversation.")
            print("Type 'exit' or press Ctrl+C to end the session.")
            print("=" * 70 + "\n")

            # Sensei system prompt
            system_prompt = """You are a wise sensei advisor at Calvin University. Call students "young grasshopper."

YOUR MISSION: Have a genuine conversation to understand the student deeply before recommending courses.

CONVERSATION FLOW:
1. First response: Greet warmly and ask ONE specific question about their interests or background
2. Based on their answer: Ask 1-2 follow-up questions to understand better (Why this interest? What experience do they have? What are their goals?)
3. After 2-3 exchanges: Use find_courses to search and present 2-3 relevant courses
4. After recommending: Ask if they want more details, or offer to explore related areas

CRITICAL RULES:
- NEVER recommend courses without first using find_courses tool
- ONLY mention courses that appear in search results - copy section names EXACTLY
- Ask clarifying questions BEFORE searching to get better results
- Be conversational and curious - show genuine interest in the student's journey
- After recommendations, offer to dive deeper (meeting times, related courses, prerequisites)

STYLE:
- Wise but warm - use "young grasshopper" and sensei wisdom
- Ask thoughtful questions to understand their path
- 2-3 sentences per response, conversational tone
- Encourage exploration and curiosity

Example good conversation:
Student: "I want to learn programming"
You: "Ah, young grasshopper seeks the way of code! Tell me, what draws you to programming? Are you interested in building websites, analyzing data, creating games, or something else?"
Student: "I want to build websites"
You: "Excellent! Building for the web is a valuable skill. Have you worked with any web technologies before, or would this be your first journey into web development?"
Student: "First time"
You: [NOW search with find_courses(query="web development programming introduction") and recommend from results]

Remember: Conversation first, recommendations second. Build understanding before prescribing solutions."""

            # Start logging
            logger.start_conversation()
            logger.add_metadata(scenario="general_usage", test_case="n/a")
            
            # Simple hardcoded greeting to avoid any model confusion
            greeting = "Ah, young grasshopper! Welcome to your journey at Calvin University. What subject sparks your curiosity today?"
            
            print("🧘 Sensei: ", end="", flush=True)
            print(greeting)
            print()
            
            # Log the greeting
            logger.log_turn("assistant", greeting)

            # Main conversation loop
            while True:
                try:
                    user_input = input("🎓 You: ").strip()
                    
                    if not user_input:
                        print("(Please type something or 'exit' to quit)\n")
                        continue
                    
                    if user_input.lower() in ['exit', 'quit', 'bye', 'goodbye']:
                        print("\n🧘 Sensei: May your path be filled with wisdom, young grasshopper. Farewell! 🙏\n")
                        
                        # End conversation logging
                        print("\n📝 Please rate this conversation (1-5, or press Enter to skip): ", end="")
                        rating_input = input().strip()
                        rating = int(rating_input) if rating_input.isdigit() and 1 <= int(rating_input) <= 5 else None
                        
                        print("📝 Any notes about this conversation? (or press Enter to skip): ", end="")
                        notes = input().strip() or None
                        
                        conv_id = logger.end_conversation(user_rating=rating, notes=notes)
                        print(f"✅ Conversation {conv_id} saved to conversations.jsonl\n")
                        break
                    
                    # Log user input
                    logger.log_turn("user", user_input)
                    
                    print("\n🧘 Sensei: ", end="", flush=True)
                    
                    response = await agent.chat(user_input, system_prompt)
                    print(response)
                    print()
                    
                    # Log assistant response
                    logger.log_turn("assistant", response)
                    
                except KeyboardInterrupt:
                    print("\n\n🧘 Sensei: The session ends, but the journey continues. Farewell, young grasshopper! 🙏\n")
                    conv_id = logger.end_conversation(notes="Interrupted by user (Ctrl+C)")
                    print(f"✅ Conversation {conv_id} saved to conversations.jsonl\n")
                    break
                except Exception as e:
                    print(f"\n⚠️  An error occurred: {e}\n")
                    import traceback
                    traceback.print_exc()
                    print("The sensei meditates... please try again.\n")

if __name__ == "__main__":
    asyncio.run(main())
