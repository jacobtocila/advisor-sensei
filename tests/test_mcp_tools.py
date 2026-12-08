import pytest
import json
import time
import sys
import os

# Add the current directory to the path so we can import mcp_service
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the tool functions directly from mcp_service
from sensei.mcp_service import find_courses, find_sections_by_department, get_section_details, load_sections

# Load sections before running tests
load_sections()

class TestFindCourses:
    """Tests for the find_courses tool"""
    
    def test_find_courses_computer_science(self):
        """Test that searching for 'computer science' returns CS courses."""
        result = find_courses("computer science")
        data = json.loads(result)
        
        assert "results" in data
        assert len(data["results"]) > 0
        
        # Check that at least one result is a CS course
        cs_found = any("CS" in r["section_name"] for r in data["results"])
        assert cs_found, "No CS courses found in computer science search"
    
    def test_find_courses_returns_ranked_results(self):
        """Test that results are ranked by relevance score."""
        result = find_courses("programming")
        data = json.loads(result)
        
        if len(data["results"]) > 1:
            scores = [r["score"] for r in data["results"]]
            # Scores should be in descending order
            assert scores == sorted(scores, reverse=True), "Results not properly ranked"
    
    def test_find_courses_empty_query(self):
        """Test that empty query returns appropriate error."""
        result = find_courses("")
        data = json.loads(result)
        
        assert "error" in data
        assert data["results"] == []
    
    def test_find_courses_no_results(self):
        """Test behavior when no courses match the query."""
        result = find_courses("zzznonexistentsubjectzzz123")
        data = json.loads(result)
        
        assert data["total_courses"] == 0
        assert data["results"] == []
    
    def test_find_courses_includes_description(self):
        """Test that results include description previews."""
        result = find_courses("mathematics")
        data = json.loads(result)
        
        if len(data["results"]) > 0:
            first_result = data["results"][0]
            assert "description" in first_result
            assert isinstance(first_result["description"], str)
    
    def test_find_courses_chemistry(self):
        """Test chemistry course search."""
        result = find_courses("chemistry")
        data = json.loads(result)
        
        assert len(data["results"]) > 0
        chem_found = any("CHEM" in r["section_name"] for r in data["results"])
        assert chem_found, "No CHEM courses found"
    
    def test_find_courses_performance(self):
        """Measure search performance."""
        start = time.time()
        result = find_courses("artificial intelligence data science programming")
        duration = time.time() - start
        
        data = json.loads(result)
        print(f"\n⏱️  Search took {duration:.3f} seconds, returned {data['total_courses']} results")
        
        assert duration < 2.0, f"Search too slow: {duration:.3f}s"


class TestCourseGrouping:
    """Sections of the same course (CS 108-A, CS 108-B) come back as one result."""

    def test_sections_merged_into_one_course(self):
        data = json.loads(find_courses("intro programming"))
        courses = [r["course"] for r in data["results"]]
        assert len(courses) == len(set(courses))
        cs108 = next(r for r in data["results"] if r["course"] == "CS 108")
        assert sorted(sec["section"] for sec in cs108["sections"]) == ["CS 108-A", "CS 108-B"]

    def test_sections_have_schedule_and_seats(self):
        data = json.loads(find_courses("intro programming"))
        cs108 = next(r for r in data["results"] if r["course"] == "CS 108")
        sec = next(x for x in cs108["sections"] if x["section"] == "CS 108-A")
        assert sec["when"] == "MWF 11:00 AM - 12:05 PM"   # date range dropped
        assert sec["seats_open"] == 8                     # 8 enrolled of 16
        assert sec["instructor"] and sec["status"] == "Open"

    def test_full_description_not_cut(self):
        """CS 106's key line ('alternative to CS 108') is near the end of its description."""
        data = json.loads(find_courses("intro programming"))
        cs106 = next(r for r in data["results"] if r["course"] == "CS 106")
        assert "alternative to CS 108" in cs106["description"]

    def test_worst_case_result_fits_agent_cap(self):
        from sensei.agent import MAX_TOOL_RESULT_CHARS
        for q in ["writing", "introduction", "history", "science research methods"]:
            assert len(find_courses(q)) < MAX_TOOL_RESULT_CHARS

    def test_labs_stay_separate(self):
        data = json.loads(find_courses("intro computing lab"))
        courses = {r["course"] for r in data["results"]}
        assert "CS 108L" in courses and "CS 108" not in {c for c in courses if c.endswith("L")}


class TestFindSectionsByDepartment:
    """Tests for the find_sections_by_department tool"""
    
    def test_find_cs_department(self):
        """Test finding all CS department sections."""
        result = find_sections_by_department("CS")
        data = json.loads(result)
        
        assert data["department"] == "CS"
        assert data["total_sections"] > 0
        
        # All results should be CS courses
        for section in data["sections"]:
            assert section["section_name"].startswith("CS")
    
    def test_department_case_insensitive(self):
        """Test that department search is case-insensitive."""
        result_upper = find_sections_by_department("MATH")
        result_lower = find_sections_by_department("math")
        
        data_upper = json.loads(result_upper)
        data_lower = json.loads(result_lower)
        
        assert data_upper["total_sections"] == data_lower["total_sections"]
    
    def test_nonexistent_department(self):
        """Test behavior with non-existent department."""
        result = find_sections_by_department("ZZZZ")
        data = json.loads(result)
        
        assert data["total_sections"] == 0
        assert data["sections"] == []
    
    def test_department_returns_section_names_only(self):
        """Test that department search returns basic info (names, titles)."""
        result = find_sections_by_department("ENGL")
        data = json.loads(result)
        
        if len(data["sections"]) > 0:
            first_section = data["sections"][0]
            assert "section_name" in first_section
            assert "title" in first_section
            # Should NOT have full description here
            assert "description" not in first_section


class TestGetSectionDetails:
    """Tests for the get_section_details tool"""
    
    def test_get_valid_section_details(self):
        """Test retrieving details for a valid section."""
        # First find a valid section
        search_result = find_courses("computer")
        search_data = json.loads(search_result)
        
        if len(search_data["results"]) > 0:
            section_name = search_data["results"][0]["section_name"]
            
            result = get_section_details(section_name)
            data = json.loads(result)
            
            assert "section_name" in data
            assert data["section_name"] == section_name
            assert "description" in data
            assert "meeting_patterns" in data or data.get("meeting_patterns") is None
    
    def test_get_nonexistent_section(self):
        """Test behavior when section doesn't exist."""
        result = get_section_details("FAKE 999-Z")
        data = json.loads(result)
        
        assert "error" in data
    
    def test_section_details_includes_all_fields(self):
        """Test that section details include expected fields."""
        search_result = find_courses("chemistry")
        search_data = json.loads(search_result)
        
        if len(search_data["results"]) > 0:
            section_name = search_data["results"][0]["section_name"]
            result = get_section_details(section_name)
            data = json.loads(result)
            
            expected_fields = [
                "section_name", "title", "subject", "level",
                "description", "hours", "instructional_format"
            ]
            
            for field in expected_fields:
                assert field in data, f"Missing field: {field}"


class TestIntegrationScenarios:
    """Integration tests that combine multiple tools"""
    
    def test_full_search_workflow(self):
        """Test a complete search workflow: search -> get details."""
        # Step 1: Search for courses
        search_result = find_courses("data science")
        search_data = json.loads(search_result)
        
        assert len(search_data["results"]) > 0
        
        # Step 2: Get details for first result
        section_name = search_data["results"][0]["section_name"]
        details_result = get_section_details(section_name)
        details_data = json.loads(details_result)
        
        assert "error" not in details_data
        assert details_data["section_name"] == section_name
    
    def test_department_then_details_workflow(self):
        """Test workflow: find by department -> get section details."""
        # Step 1: Get all sections in a department
        dept_result = find_sections_by_department("MATH")
        dept_data = json.loads(dept_result)
        
        if len(dept_data["sections"]) > 0:
            # Step 2: Get details for first section
            section_name = dept_data["sections"][0]["section_name"]
            details_result = get_section_details(section_name)
            details_data = json.loads(details_result)
            
            assert "error" not in details_data
            assert "MATH" in details_data["section_name"]


class TestPerformance:
    """Performance and load tests"""
    
    def test_multiple_searches_performance(self):
        """Test performance of multiple consecutive searches."""
        queries = ["computer", "mathematics", "writing", "science", "history"]
        
        start = time.time()
        for query in queries:
            find_courses(query)
        duration = time.time() - start
        
        avg_time = duration / len(queries)
        print(f"\n⏱️  {len(queries)} searches took {duration:.3f}s (avg: {avg_time:.3f}s per search)")
        
        assert avg_time < 0.5, f"Average search time too slow: {avg_time:.3f}s"
    
    def test_large_department_retrieval(self):
        """Test retrieving a department with many sections."""
        start = time.time()
        result = find_sections_by_department("CORE")  # Likely has many sections
        duration = time.time() - start
        
        data = json.loads(result)
        print(f"\n⏱️  Retrieved {data['total_sections']} CORE sections in {duration:.3f}s")
        
        assert duration < 1.0, f"Department retrieval too slow: {duration:.3f}s"


# Run tests with: uv run pytest test_mcp_tools.py -v
# Run with print output: uv run pytest test_mcp_tools.py -v -s


class TestForcedSearchQuery:
    """The agent's last-resort search must find sensible courses on the real catalog."""

    def test_ai_society_question_finds_cs300(self):
        from sensei.tools import keyword_query
        msg = ("What if I'm more experienced with computer programming and want to write code "
               "using artificial intelligence and learn how it impacts society and communities?")
        data = json.loads(find_courses(keyword_query(msg)))
        assert "CS 300" in [r["course"] for r in data["results"]]

    def test_beginner_coding_question_finds_cs108(self):
        from sensei.tools import keyword_query
        data = json.loads(find_courses(keyword_query(
            "I'm interested in learning how to code. What classes can I take as a beginner?")))
        assert "CS 108" in [r["course"] for r in data["results"]]
