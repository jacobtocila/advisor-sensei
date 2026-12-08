# uv run mcp dev mcp_service.py

import json
import math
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

def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation for matching"""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return text

# ---- Search index ------------------------------------------------------------
# Word-overlap search, improved three ways:
#   1. stems:    "coding"/"codes" -> "cod", "courses" -> "cours" (same on both sides)
#   2. IDF:      rare words ("robotics") count more than common ones ("learning")
#   3. synonyms: student words the catalog doesn't use ("coding") add catalog words
# Still keyword search; v3's hybrid (embedding) search will replace the matching.

_FILLER = set("""a an and are as at be by for from how i in into is it of on or the to with
what which who want class classes course courses about""".split())

SYNONYMS = {
    "code": ["programming", "computing", "software"], "coding": ["programming", "computing", "software"],
    "coder": ["programming"], "programmer": ["programming"], "program": ["programming"],
    "ai": ["artificial", "intelligence"], "artificial": ["ai"], "intelligence": ["ai"],
    "ml": ["machine", "learning", "data", "predictive"],
    "robot": ["robotics", "engineering"], "robotics": ["engineering", "mechanical"],
    "beginner": ["introduction", "introductory"], "beginners": ["introduction", "introductory"],
    "intro": ["introduction", "introductory"], "basics": ["introduction", "fundamentals"],
    "web": ["internet", "website"], "website": ["web"], "app": ["software", "programming"],
    "stats": ["statistics"], "econ": ["economics"], "psych": ["psychology"],
    "bio": ["biology"], "chem": ["chemistry"], "comp": ["computer"],
}


def stem(word: str) -> str:
    """Tiny suffix stripper; consistent on both sides is all that matters."""
    for suf in ("ings", "ing", "ies", "ed", "es", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            word = word[: -len(suf)] + ("y" if suf == "ies" else "")
            break
    return word   # note: no double-consonant rule; it merged "programming" into "program"


def tokens(text: str) -> set[str]:
    return {stem(w) for w in normalize_text(text).split() if w not in _FILLER}


PHRASE_SYNONYMS = {
    "machine learning": ["data", "predictive", "analytics", "ai"],
    "artificial intelligence": ["ai"],
    "computer science": ["computing", "programming"],
    "data science": ["data", "analytics"],
}
SYNONYM_WEIGHT = 0.5   # synonyms help recall but must not outrank the student's own words
# Level words say *how hard*, not *what about*. They nudge ranking but never drive it,
# or "intro programming" matches "Intro to American Lit".
LEVEL_WORDS = {stem(w) for w in """intro introduction introductory beginner beginners basic basics
fundamental fundamentals elementary general survey advanced""".split()}
LEVEL_WEIGHT = 0.3
TITLE_BONUS = 1.5      # a match in the course title beats one buried in the description


def query_tokens_for(query: str) -> tuple[set[str], set[str]]:
    """(the student's own stemmed words, extra synonym stems)."""
    text = normalize_text(query)
    raw = [w for w in text.split() if w not in _FILLER]
    extra = []
    for w in raw:
        extra += SYNONYMS.get(w, [])
    for phrase, words in PHRASE_SYNONYMS.items():
        if phrase in text:
            extra += words
    own = {stem(w) for w in raw}
    return own, {stem(w) for w in extra} - own


section_tokens: list[set[str]] = []
title_tokens: list[set[str]] = []
idf: dict[str, float] = {}


def build_index():
    """Precompute token sets and IDF weights once, not on every search."""
    global section_tokens, title_tokens, idf
    section_tokens = [tokens(" ".join([
        s.get("SectionTitle", ""), s.get("CourseDescription", ""),
        s.get("SectionSubject", ""), s.get("PublicNotes") or "",
    ])) for s in course_sections]
    title_tokens = [tokens(s.get("SectionTitle", "")) for s in course_sections]
    n = max(len(section_tokens), 1)
    df: dict[str, int] = {}
    for toks in section_tokens:
        for t in toks:
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log(1 + n / c) for t, c in df.items()}


# Load sections and index them on startup
load_sections()
build_index()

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
    
    own, extra = query_tokens_for(query)
    if not own:
        return json.dumps({"query": query, "total_courses": 0, "results": [],
                           "hint": "Query had no searchable words. Use topic words."})
    # Unknown words get a small weight instead of zero so the math never divides by 0.
    def base(t):
        return idf.get(t, 0.5) * (LEVEL_WEIGHT if t in LEVEL_WORDS else 1.0)
    weight = {t: base(t) for t in own}
    weight.update({t: SYNONYM_WEIGHT * base(t) for t in extra})
    total_weight = sum(base(t) for t in own)   # perfect match on own words ~ 1.0
    q = own | extra
    by_course: dict[str, dict] = {}

    for section, text_tokens, title in zip(course_sections, section_tokens, title_tokens):
        overlap = q & text_tokens

        if len(overlap) > 0:
            raw_score = sum(weight[t] * (TITLE_BONUS if t in title else 1.0) for t in overlap)
            score = round(raw_score / total_weight, 3)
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

    out = {
        "query": query,
        "total_courses": len(results),
        "results": results[:MAX_SEARCH_RESULTS]
    }
    if not results:
        out["hint"] = ("No matches. Search again yourself with different or broader words "
                       "(a subject name like 'computer science' often works).")
    return json.dumps(out)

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
