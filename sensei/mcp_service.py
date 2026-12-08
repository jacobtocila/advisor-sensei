# uv run mcp dev mcp_service.py

import json

from sensei.paths import DATA_FILE
import re
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Course Advisor Service")

# Load course sections data
course_sections = []

def load_sections():
    """Load sections from JSON file"""
    global course_sections
    try:
        with open(DATA_FILE, "r") as f:
            sections = json.load(f)
        # Filter for undergraduate courses at Grand Rapids Campus
        course_sections = [
            s for s in sections
            if s.get("AcademicLevel") == "Undergraduate"
            and s.get("Campus") == "Grand Rapids Campus"
        ]
        print(f"Loaded {len(course_sections)} undergraduate sections from Grand Rapids Campus")
    except FileNotFoundError:
        print("Warning: AY25FA25_Sections.json not found. Tools will return empty results.")
        course_sections = []

# Load sections on startup
load_sections()

def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation for matching"""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return text

@mcp.tool()
def find_courses(query: str) -> str:
    """
    Search for courses by text query across course titles, descriptions, and subject areas.
    Returns a ranked list of matching courses with basic information.
    
    Args:
        query: Search terms (e.g., "artificial intelligence", "chemistry", "writing")
    
    Returns:
        JSON string with list of matching courses, ranked by relevance
    """
    # print(f"[DEBUG] find_courses called with query: {query}")  # Uncomment for debugging
    
    if not query.strip():
        return json.dumps({"error": "Query cannot be empty", "results": []})
    
    query_tokens = set(normalize_text(query).split())
    results = []
    
    for section in course_sections:
        # Build searchable text from multiple fields
        searchable_text = " ".join([
            section.get("SectionTitle", ""),
            section.get("CourseDescription", ""),
            section.get("SectionSubject", ""),
            section.get("PublicNotes", ""),
        ])
        
        text_tokens = set(normalize_text(searchable_text).split())
        overlap = query_tokens & text_tokens
        
        if len(overlap) > 0:
            score = len(overlap) / len(query_tokens)
            results.append({
                "score": score,
                "section_name": section.get("SectionName"),
                "title": section.get("SectionTitle"),
                "subject": section.get("SectionSubject"),
                "level": section.get("CourseLevel"),
                "description_preview": section.get("CourseDescription", "")[:150] + "..."
            })
    
    # Sort by relevance score
    results.sort(key=lambda x: x["score"], reverse=True)
    
    return json.dumps({
        "query": query,
        "total_results": len(results),
        "results": results[:20]  # Limit to top 20
    }, indent=2)

@mcp.tool()
def find_sections_by_department(department: str) -> str:
    """
    Find all course sections in a specific department.
    Returns section names only - use get_section_details() for more information.
    
    Args:
        department: Department code (e.g., "CS", "ENGL", "MATH", "CHEM", "DATA")
    
    Returns:
        JSON string with list of section names in that department
    """
    # print(f"[DEBUG] find_sections_by_department called with: {department}")  # Uncomment for debugging
    
    dept_upper = department.upper().strip()
    
    matching_sections = [
        {
            "section_name": s.get("SectionName"),
            "title": s.get("SectionTitle"),
            "level": s.get("CourseLevel")
        }
        for s in course_sections
        if s.get("Subject_RefID", "").upper() == dept_upper
    ]
    
    return json.dumps({
        "department": dept_upper,
        "total_sections": len(matching_sections),
        "sections": matching_sections
    }, indent=2)

@mcp.tool()
def get_section_details(section_name: str) -> str:
    """
    Get complete details about a specific course section.
    
    Args:
        section_name: Full section name (e.g., "CS 108-A", "ENGL 101-B")
    
    Returns:
        JSON string with all available information about the section
    """
    # print(f"[DEBUG] get_section_details called with: {section_name}")  # Uncomment for debugging
    
    section_name = section_name.strip()
    
    for section in course_sections:
        if section.get("SectionName") == section_name:
            return json.dumps({
                "section_name": section.get("SectionName"),
                "title": section.get("SectionTitle"),
                "subject": section.get("SectionSubject"),
                "level": section.get("CourseLevel"),
                "description": section.get("CourseDescription"),
                "hours": section.get("SectionHours"),
                "meeting_patterns": section.get("MeetingPatterns"),
                "location": section.get("Locations"),
                "instructional_format": section.get("InstructionalFormat"),
                "enrolled_capacity": section.get("EnrolledCapacity"),
                "status": section.get("SectionStatus"),
                "start_date": section.get("SectionStartDate"),
                "end_date": section.get("SectionEndDate"),
                "public_notes": section.get("PublicNotes"),
                "delivery_mode": section.get("DeliveryMode")
            }, indent=2)
    
    return json.dumps({
        "error": f"Section '{section_name}' not found",
        "suggestion": "Check the section name format (e.g., 'CS 108-A')"
    })

@mcp.tool()
def get_conversation_context(current_topic: str, student_interests: list[str], recommended_courses: list[str]) -> str:
    """
    Internal tool for the advisor to track conversation state and avoid repetition.
    
    Args:
        current_topic: What the conversation is currently focused on
        student_interests: List of interests/goals the student has mentioned
        recommended_courses: List of courses already recommended (by section name)
    
    Returns:
        JSON summary of conversation state for the advisor's reference
    """
    # print(f"[DEBUG] get_conversation_context called")  # Uncomment for debugging
    
    return json.dumps({
        "current_topic": current_topic,
        "student_interests": student_interests,
        "courses_already_recommended": recommended_courses,
        "reminder": "Use this context to avoid repeating recommendations and to personalize advice"
    }, indent=2)

if __name__ == "__main__":
    mcp.run(transport="stdio")
