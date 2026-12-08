#!/usr/bin/env python3
"""
Performance measurement script for Course Advisor Bot v2.0
Measures latency, throughput, and resource usage.
"""

import time
import json
import sys
import os
from statistics import mean, median, stdev

# Import MCP tools for direct testing
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcp_service import find_courses, find_sections_by_department, get_section_details, load_sections

# Load data
load_sections()

def measure_tool_latency(tool_func, args, runs=10):
    """Measure average latency for a tool call"""
    latencies = []
    
    for _ in range(runs):
        start = time.time()
        result = tool_func(**args)
        end = time.time()
        latencies.append(end - start)
    
    return {
        "mean": mean(latencies),
        "median": median(latencies),
        "std_dev": stdev(latencies) if len(latencies) > 1 else 0,
        "min": min(latencies),
        "max": max(latencies)
    }

def measure_throughput(tool_func, test_cases, time_limit=5.0):
    """Measure how many calls can be completed in time_limit seconds"""
    count = 0
    start = time.time()
    
    while time.time() - start < time_limit:
        for args in test_cases:
            tool_func(**args)
            count += 1
            
            if time.time() - start >= time_limit:
                break
    
    duration = time.time() - start
    throughput = count / duration
    
    return {
        "total_calls": count,
        "duration_seconds": duration,
        "calls_per_second": throughput
    }

def measure_result_sizes(tool_func, test_cases):
    """Measure result sizes returned by tool"""
    sizes = []
    result_counts = []
    
    for args in test_cases:
        result_str = tool_func(**args)
        result_data = json.loads(result_str)
        
        # Size in bytes
        sizes.append(len(result_str))
        
        # Number of results
        if "results" in result_data:
            result_counts.append(len(result_data["results"]))
        elif "sections" in result_data:
            result_counts.append(len(result_data["sections"]))
    
    return {
        "avg_size_bytes": mean(sizes) if sizes else 0,
        "max_size_bytes": max(sizes) if sizes else 0,
        "avg_result_count": mean(result_counts) if result_counts else 0,
        "max_result_count": max(result_counts) if result_counts else 0
    }

def run_performance_tests():
    """Run complete performance test suite"""
    print("\n" + "="*70)
    print("⚡ PERFORMANCE MEASUREMENT - Course Advisor Bot v2.0")
    print("="*70)
    
    # Test cases for each tool
    find_courses_tests = [
        {"query": "computer science"},
        {"query": "artificial intelligence"},
        {"query": "mathematics"},
        {"query": "chemistry"},
        {"query": "writing"}
    ]
    
    department_tests = [
        {"department": "CS"},
        {"department": "MATH"},
        {"department": "ENGL"},
        {"department": "CHEM"},
        {"department": "DATA"}
    ]
    
    # Get some actual section names for detail tests
    cs_result = json.loads(find_courses("computer"))
    section_detail_tests = []
    if cs_result["results"]:
        for result in cs_result["results"][:5]:
            section_detail_tests.append({"section_name": result["section_name"]})
    
    # === LATENCY TESTS ===
    print("\n📊 LATENCY MEASUREMENTS (10 runs each)")
    print("-" * 70)
    
    print("\n🔧 find_courses()")
    fc_latency = measure_tool_latency(find_courses, {"query": "computer science"}, runs=10)
    print(f"   Mean:   {fc_latency['mean']*1000:.2f}ms")
    print(f"   Median: {fc_latency['median']*1000:.2f}ms")
    print(f"   Std Dev: {fc_latency['std_dev']*1000:.2f}ms")
    print(f"   Range: {fc_latency['min']*1000:.2f}ms - {fc_latency['max']*1000:.2f}ms")
    
    print("\n🔧 find_sections_by_department()")
    dept_latency = measure_tool_latency(find_sections_by_department, {"department": "CS"}, runs=10)
    print(f"   Mean:   {dept_latency['mean']*1000:.2f}ms")
    print(f"   Median: {dept_latency['median']*1000:.2f}ms")
    print(f"   Std Dev: {dept_latency['std_dev']*1000:.2f}ms")
    print(f"   Range: {dept_latency['min']*1000:.2f}ms - {dept_latency['max']*1000:.2f}ms")
    
    if section_detail_tests:
        print("\n🔧 get_section_details()")
        detail_latency = measure_tool_latency(get_section_details, section_detail_tests[0], runs=10)
        print(f"   Mean:   {detail_latency['mean']*1000:.2f}ms")
        print(f"   Median: {detail_latency['median']*1000:.2f}ms")
        print(f"   Std Dev: {detail_latency['std_dev']*1000:.2f}ms")
        print(f"   Range: {detail_latency['min']*1000:.2f}ms - {detail_latency['max']*1000:.2f}ms")
    
    # === THROUGHPUT TESTS ===
    print("\n\n📈 THROUGHPUT MEASUREMENTS (5 second tests)")
    print("-" * 70)
    
    print("\n🔧 find_courses() throughput")
    fc_throughput = measure_throughput(find_courses, find_courses_tests, time_limit=5.0)
    print(f"   Total calls: {fc_throughput['total_calls']}")
    print(f"   Duration: {fc_throughput['duration_seconds']:.2f}s")
    print(f"   Throughput: {fc_throughput['calls_per_second']:.2f} calls/second")
    
    print("\n🔧 find_sections_by_department() throughput")
    dept_throughput = measure_throughput(find_sections_by_department, department_tests, time_limit=5.0)
    print(f"   Total calls: {dept_throughput['total_calls']}")
    print(f"   Duration: {dept_throughput['duration_seconds']:.2f}s")
    print(f"   Throughput: {dept_throughput['calls_per_second']:.2f} calls/second")
    
    # === RESULT SIZE TESTS ===
    print("\n\n💾 RESULT SIZE MEASUREMENTS")
    print("-" * 70)
    
    print("\n🔧 find_courses() result sizes")
    fc_sizes = measure_result_sizes(find_courses, find_courses_tests)
    print(f"   Avg size: {fc_sizes['avg_size_bytes']:.0f} bytes")
    print(f"   Max size: {fc_sizes['max_size_bytes']} bytes")
    print(f"   Avg results: {fc_sizes['avg_result_count']:.1f} courses")
    print(f"   Max results: {fc_sizes['max_result_count']} courses")
    
    print("\n🔧 find_sections_by_department() result sizes")
    dept_sizes = measure_result_sizes(find_sections_by_department, department_tests)
    print(f"   Avg size: {dept_sizes['avg_size_bytes']:.0f} bytes")
    print(f"   Max size: {dept_sizes['max_size_bytes']} bytes")
    print(f"   Avg results: {dept_sizes['avg_result_count']:.1f} sections")
    print(f"   Max results: {dept_sizes['max_result_count']} sections")
    
    # === SUMMARY ===
    print("\n" + "="*70)
    print("📋 PERFORMANCE SUMMARY")
    print("="*70)
    
    print("\n✅ Latency Goals:")
    print(f"   find_courses: {'✓ PASS' if fc_latency['mean'] < 0.1 else '✗ FAIL'} (target: <100ms, actual: {fc_latency['mean']*1000:.0f}ms)")
    print(f"   find_sections_by_department: {'✓ PASS' if dept_latency['mean'] < 0.1 else '✗ FAIL'} (target: <100ms, actual: {dept_latency['mean']*1000:.0f}ms)")
    if section_detail_tests:
        print(f"   get_section_details: {'✓ PASS' if detail_latency['mean'] < 0.05 else '✗ FAIL'} (target: <50ms, actual: {detail_latency['mean']*1000:.0f}ms)")
    
    print("\n✅ Throughput Goals:")
    print(f"   find_courses: {'✓ PASS' if fc_throughput['calls_per_second'] > 10 else '✗ FAIL'} (target: >10/s, actual: {fc_throughput['calls_per_second']:.1f}/s)")
    print(f"   find_sections_by_department: {'✓ PASS' if dept_throughput['calls_per_second'] > 10 else '✗ FAIL'} (target: >10/s, actual: {dept_throughput['calls_per_second']:.1f}/s)")
    
    print("\n💡 Recommendations:")
    
    if fc_latency['mean'] > 0.1:
        print("   - find_courses is slow. Consider caching or indexing improvements.")
    
    if dept_latency['mean'] > 0.1:
        print("   - find_sections_by_department is slow. Consider pre-grouping by department.")
    
    if fc_sizes['max_size_bytes'] > 10000:
        print("   - Some find_courses results are large. Consider pagination or limiting results.")
    
    if fc_latency['mean'] < 0.1 and dept_latency['mean'] < 0.1:
        print("   - All tools meet latency targets! ✓")
    
    print("\n" + "="*70)
    print("✅ Performance measurement complete!")
    print("="*70 + "\n")
    
    # Save results to JSON
    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "latency": {
            "find_courses": fc_latency,
            "find_sections_by_department": dept_latency,
            "get_section_details": detail_latency if section_detail_tests else None
        },
        "throughput": {
            "find_courses": fc_throughput,
            "find_sections_by_department": dept_throughput
        },
        "result_sizes": {
            "find_courses": fc_sizes,
            "find_sections_by_department": dept_sizes
        }
    }
    
    with open("performance_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("📁 Detailed results saved to performance_results.json\n")

if __name__ == "__main__":
    run_performance_tests()
