# uv run mcp dev mcp_service.py

import json
import sys

from sensei.paths import DATA_FILE
import re
from mcp.server.fastmcp import FastMCP

# WARNING level keeps "Processing request..." INFO lines out of the chat window
mcp = FastMCP("Course Advisor Service", log_level="WARNING")

MAX_SEARCH_RESULTS = 8  # a 4B model reasons better over a few rich hits than many thin ones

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
        # stderr, not stdout: stdout is the MCP protocol channel when run over stdio
        print(f"Loaded {len(course_sections)} undergraduate sections from Grand Rapids Campus", file=sys.stderr)
    except FileNotFoundError:
        print("Warning: AY25FA25_Sections.json not found. Tools will return empty results.", file=sys.stderr)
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

def section_summary(section: dict) -> dict:
    """Compact per-section info a student cares about: when, seats, who."""
    when = section.get("MeetingPatterns") or ""
    when = " ".join(p.strip() for p in when.split("|")[:2]) or "TBA"  # drop the date range
    enrolled, _, cap = (section.get("EnrolledCapacity") or "").partition("/")
    seats = None
    if enrolled.strip().isdigit() and cap.strip().isdigit():
        seats = max(int(cap) - int(enrolled), 0)
    return {
        "section": section.get("SectionName"),
        "when": when,
        "seats_open": seats,
        "status": section.get("SectionStatus"),
        "instructor": section.get("Instructors") or "TBA",
    }

def course_code(section_name: str) -> str:
    """'CS 108-A' -> 'CS 108'. Labs stay separate: 'CS 108L-A' -> 'CS 108L'."""
    return section_name.rsplit("-", 1)[0].strip() if "-" in section_name else section_name

@mcp.tool()
def find_courses(query: str) -> str:
    """
    Search the Calvin University Fall 2025 catalog by topic. Use this first whenever
    the student describes an interest, goal, or subject. Pass the key topic words from
    the student's request, not a full sentence (good: "biology evolution genetics",
    bad: "I want to learn about how living things change").
    Returns up to 8 courses ranked by keyword match, each with its full catalog
    description and every section's days/times, open seats, and instructor.
    Sections of one course (CS 108-A, CS 108-B) are the same class at different times.
    """
    # print(f"[DEBUG] find_courses called with query: {query}")  # Uncomment for debugging
    
    if not query.strip():
        return json.dumps({"error": "Query cannot be empty", "results": []})
    
    query_tokens = set(normalize_text(query).split())
    by_course: dict[str, dict] = {}
    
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
            name = section.get("SectionName", "")
            course = course_code(name)
            if course in by_course:
                # Same course, another section (CS 108-A, CS 108-B): merge, don't repeat
                by_course[course]["sections"].append(section_summary(section))
                by_course[course]["score"] = max(by_course[course]["score"], score)
                continue
            by_course[course] = {
                "score": score,
                "course": course,
                "title": section.get("SectionTitle"),
                "credits": section.get("SectionHours"),
                "sections": [section_summary(section)],
                "section_name": name,  # first section; pass to get_section_details
                "subject": section.get("SectionSubject"),
                "level": section.get("CourseLevel"),
                "description": section.get("CourseDescription", ""),
            }

    results = sorted(by_course.values(), key=lambda x: x["score"], reverse=True)

    return json.dumps({
        "query": query,
        "total_courses": len(results),
        "results": results[:MAX_SEARCH_RESULTS]
    })

@mcp.tool()
def find_sections_by_department(department: str) -> str:
    """
    List every section in one department. Use this only when the student names a
    department or asks what a department offers. department is the subject code,
    e.g. "CS", "MATH", "BIOL", "ENGL", "CHEM", "DATA", "PSYC".
    Returns section names and titles only; call get_section_details for more.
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
    })

@mcp.tool()
def get_section_details(section_name: str) -> str:
    """
    Get full details for one section: description, meeting times, location, credit
    hours, capacity, status. section_name must be an exact name returned by another
    tool, e.g. "CS 108-A". Use this when the student asks about a specific course.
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
            })
    
    return json.dumps({
        "error": f"Section '{section_name}' not found",
        "suggestion": "Check the section name format (e.g., 'CS 108-A')"
    })

if __name__ == "__main__":
    mcp.run(transport="stdio")
