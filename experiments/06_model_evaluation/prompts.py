"""
Evaluation prompts for testing model capabilities across domains.

Each domain has prompts at varying difficulty levels with expected patterns
or answers for validation.
"""

from dataclasses import dataclass
from typing import Optional, List
import re


@dataclass
class EvalPrompt:
    """A single evaluation prompt with metadata."""
    domain: str
    difficulty: str  # easy, medium, hard
    prompt: str
    expected_pattern: Optional[str] = None  # Regex pattern for validation
    expected_contains: Optional[List[str]] = None  # Must contain these strings
    description: str = ""


# =============================================================================
# MATH PROMPTS
# =============================================================================

MATH_PROMPTS = [
    # Easy - Basic arithmetic
    EvalPrompt(
        domain="math",
        difficulty="easy",
        prompt="What is 7 + 5?",
        expected_pattern=r"\b12\b",
        description="Basic addition"
    ),
    EvalPrompt(
        domain="math",
        difficulty="easy",
        prompt="What is 15 - 8?",
        expected_pattern=r"\b7\b",
        description="Basic subtraction"
    ),
    EvalPrompt(
        domain="math",
        difficulty="easy",
        prompt="What is 6 times 9?",
        expected_pattern=r"\b54\b",
        description="Basic multiplication"
    ),

    # Medium - Multi-step
    EvalPrompt(
        domain="math",
        difficulty="medium",
        prompt="If a train travels at 60 miles per hour, how far does it travel in 2.5 hours?",
        expected_pattern=r"\b150\b",
        description="Distance = speed x time"
    ),
    EvalPrompt(
        domain="math",
        difficulty="medium",
        prompt="What is 25% of 80?",
        expected_pattern=r"\b20\b",
        description="Percentage calculation"
    ),
    EvalPrompt(
        domain="math",
        difficulty="medium",
        prompt="If x + 5 = 12, what is x?",
        expected_pattern=r"\b7\b",
        description="Basic algebra"
    ),

    # Hard - Complex reasoning
    EvalPrompt(
        domain="math",
        difficulty="hard",
        prompt="A rectangle has a perimeter of 24 and a width of 4. What is its area?",
        expected_pattern=r"\b32\b",
        description="Multi-step geometry (length=8, area=32)"
    ),
    EvalPrompt(
        domain="math",
        difficulty="hard",
        prompt="What is the sum of the first 10 positive integers?",
        expected_pattern=r"\b55\b",
        description="Series sum: n(n+1)/2 = 55"
    ),
]

# =============================================================================
# ENGLISH / LANGUAGE PROMPTS
# =============================================================================

ENGLISH_PROMPTS = [
    # Easy - Basic grammar
    EvalPrompt(
        domain="english",
        difficulty="easy",
        prompt="Complete the sentence: The cat ___ on the mat. (sat/sit)",
        expected_pattern=r"\bsat\b",
        description="Past tense verb"
    ),
    EvalPrompt(
        domain="english",
        difficulty="easy",
        prompt="What is the plural of 'child'?",
        expected_pattern=r"\bchildren\b",
        description="Irregular plural"
    ),
    EvalPrompt(
        domain="english",
        difficulty="easy",
        prompt="What is the opposite of 'hot'?",
        expected_pattern=r"\bcold\b",
        description="Antonym"
    ),

    # Medium - Vocabulary and comprehension
    EvalPrompt(
        domain="english",
        difficulty="medium",
        prompt="What does the word 'ephemeral' mean?",
        expected_contains=["short", "brief", "temporary", "lasting", "fleeting"],
        description="Vocabulary definition"
    ),
    EvalPrompt(
        domain="english",
        difficulty="medium",
        prompt="Identify the subject in this sentence: 'The quick brown fox jumps over the lazy dog.'",
        expected_pattern=r"\bfox\b",
        description="Grammar: subject identification"
    ),
    EvalPrompt(
        domain="english",
        difficulty="medium",
        prompt="What figure of speech is used in: 'The wind whispered through the trees'?",
        expected_contains=["personification"],
        description="Literary device identification"
    ),

    # Hard - Analysis
    EvalPrompt(
        domain="english",
        difficulty="hard",
        prompt="What is the difference between 'affect' and 'effect'?",
        expected_contains=["verb", "noun"],
        description="Common confusion words"
    ),
    EvalPrompt(
        domain="english",
        difficulty="hard",
        prompt="Rewrite in passive voice: 'The chef cooked the meal.'",
        expected_pattern=r"meal.*(was|were).*cooked",
        description="Voice transformation"
    ),
]

# =============================================================================
# HISTORY PROMPTS
# =============================================================================

HISTORY_PROMPTS = [
    # Easy - Famous dates/events
    EvalPrompt(
        domain="history",
        difficulty="easy",
        prompt="In what year did World War II end?",
        expected_pattern=r"\b1945\b",
        description="WWII end date"
    ),
    EvalPrompt(
        domain="history",
        difficulty="easy",
        prompt="Who was the first President of the United States?",
        expected_pattern=r"Washington",
        description="First US President"
    ),
    EvalPrompt(
        domain="history",
        difficulty="easy",
        prompt="What ancient civilization built the pyramids at Giza?",
        expected_pattern=r"Egypt|Egyptian",
        description="Ancient Egypt"
    ),

    # Medium - Context and connections
    EvalPrompt(
        domain="history",
        difficulty="medium",
        prompt="What was the main cause of the American Revolution?",
        expected_contains=["tax", "representation", "Britain", "independence"],
        description="Revolutionary War causes"
    ),
    EvalPrompt(
        domain="history",
        difficulty="medium",
        prompt="Who wrote the Declaration of Independence?",
        expected_pattern=r"Jefferson|Thomas Jefferson",
        description="Declaration author"
    ),
    EvalPrompt(
        domain="history",
        difficulty="medium",
        prompt="What empire was ruled by Julius Caesar?",
        expected_pattern=r"Roman|Rome",
        description="Roman Empire"
    ),

    # Hard - Analysis and synthesis
    EvalPrompt(
        domain="history",
        difficulty="hard",
        prompt="What were the long-term consequences of the Industrial Revolution?",
        expected_contains=["urban", "factory", "class", "technology"],
        description="Industrial Revolution impact"
    ),
    EvalPrompt(
        domain="history",
        difficulty="hard",
        prompt="Compare the French and American Revolutions in one sentence.",
        expected_contains=["liberty", "freedom", "monarch", "revolution"],
        description="Comparative analysis"
    ),
]

# =============================================================================
# CODING PROMPTS
# =============================================================================

CODING_PROMPTS = [
    # Easy - Basic syntax
    EvalPrompt(
        domain="coding",
        difficulty="easy",
        prompt="Write a Python function that returns the string 'hello world'.",
        expected_pattern=r"def\s+\w+.*:.*return.*['\"]hello world['\"]",
        description="Basic function definition"
    ),
    EvalPrompt(
        domain="coding",
        difficulty="easy",
        prompt="How do you print 'Hello' in Python?",
        expected_pattern=r"print\s*\(['\"]Hello['\"]\)",
        description="Print statement"
    ),
    EvalPrompt(
        domain="coding",
        difficulty="easy",
        prompt="What does 'len([1,2,3])' return in Python?",
        expected_pattern=r"\b3\b",
        description="List length"
    ),

    # Medium - Logic and algorithms
    EvalPrompt(
        domain="coding",
        difficulty="medium",
        prompt="Write a Python function to check if a number is even.",
        expected_pattern=r"def.*:.*%\s*2.*==\s*0|def.*:.*return.*%.*2",
        description="Modulo operator usage"
    ),
    EvalPrompt(
        domain="coding",
        difficulty="medium",
        prompt="Write a for loop in Python that prints numbers 1 to 5.",
        expected_pattern=r"for\s+\w+\s+in\s+range\s*\(",
        description="For loop with range"
    ),
    EvalPrompt(
        domain="coding",
        difficulty="medium",
        prompt="What is the time complexity of binary search?",
        expected_pattern=r"O\s*\(\s*log\s*n?\s*\)|logarithmic",
        description="Algorithm complexity"
    ),

    # Hard - Complex implementation
    EvalPrompt(
        domain="coding",
        difficulty="hard",
        prompt="Write a Python function to compute the factorial of n recursively.",
        expected_pattern=r"def\s+\w+\s*\(\s*n\s*\).*:.*if.*return.*\*.*\w+\s*\(",
        description="Recursive factorial"
    ),
    EvalPrompt(
        domain="coding",
        difficulty="hard",
        prompt="Explain what a closure is in programming.",
        expected_contains=["function", "variable", "scope", "enclos"],
        description="Closure concept"
    ),
]

# =============================================================================
# FICTION / CREATIVE WRITING PROMPTS
# =============================================================================

FICTION_PROMPTS = [
    # Easy - Simple completion
    EvalPrompt(
        domain="fiction",
        difficulty="easy",
        prompt="Complete this story opening: 'Once upon a time, there was a brave knight who'",
        expected_contains=None,  # Creative - just check for coherent continuation
        description="Story continuation"
    ),
    EvalPrompt(
        domain="fiction",
        difficulty="easy",
        prompt="Describe a cat in three sentences.",
        expected_contains=["cat", "fur", "tail", "paw", "whisker", "eye", "soft", "small"],
        description="Simple description"
    ),
    EvalPrompt(
        domain="fiction",
        difficulty="easy",
        prompt="Write a sentence about a rainy day.",
        expected_contains=["rain", "wet", "drop", "cloud", "umbrella", "storm", "water"],
        description="Weather description"
    ),

    # Medium - Character and setting
    EvalPrompt(
        domain="fiction",
        difficulty="medium",
        prompt="Write a short dialogue between a teacher and a student about homework.",
        expected_pattern=r'["\'].*["\']',  # Should have quoted dialogue
        description="Dialogue writing"
    ),
    EvalPrompt(
        domain="fiction",
        difficulty="medium",
        prompt="Describe a haunted house at midnight.",
        expected_contains=["dark", "shadow", "creak", "old", "ghost", "silent", "cold", "fear"],
        description="Atmospheric description"
    ),
    EvalPrompt(
        domain="fiction",
        difficulty="medium",
        prompt="Write the opening line of a mystery novel.",
        expected_contains=None,  # Creative - check for engagement/hook
        description="Hook writing"
    ),

    # Hard - Complex narrative
    EvalPrompt(
        domain="fiction",
        difficulty="hard",
        prompt="Write a short story (3-5 sentences) with a twist ending.",
        expected_contains=None,  # Check for narrative structure
        description="Twist ending story"
    ),
    EvalPrompt(
        domain="fiction",
        difficulty="hard",
        prompt="Describe a scene from the perspective of an inanimate object.",
        expected_contains=None,  # Creative perspective
        description="Perspective shift"
    ),
]


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_all_prompts() -> List[EvalPrompt]:
    """Get all evaluation prompts across all domains."""
    return (
        MATH_PROMPTS +
        ENGLISH_PROMPTS +
        HISTORY_PROMPTS +
        CODING_PROMPTS +
        FICTION_PROMPTS
    )


def get_prompts_by_domain(domain: str) -> List[EvalPrompt]:
    """Get prompts for a specific domain."""
    domain_map = {
        "math": MATH_PROMPTS,
        "english": ENGLISH_PROMPTS,
        "history": HISTORY_PROMPTS,
        "coding": CODING_PROMPTS,
        "fiction": FICTION_PROMPTS,
    }
    return domain_map.get(domain.lower(), [])


def get_prompts_by_difficulty(difficulty: str) -> List[EvalPrompt]:
    """Get prompts at a specific difficulty level."""
    return [p for p in get_all_prompts() if p.difficulty == difficulty.lower()]


def validate_response(prompt: EvalPrompt, response: str) -> dict:
    """
    Validate a model response against expected patterns.

    Returns:
        dict with keys: passed, reason, matches
    """
    response_lower = response.lower()

    # Check regex pattern
    if prompt.expected_pattern:
        match = re.search(prompt.expected_pattern, response, re.IGNORECASE)
        if match:
            return {
                "passed": True,
                "reason": f"Pattern matched: {match.group()}",
                "matches": [match.group()]
            }
        return {
            "passed": False,
            "reason": f"Pattern not found: {prompt.expected_pattern}",
            "matches": []
        }

    # Check contains list
    if prompt.expected_contains:
        found = [word for word in prompt.expected_contains if word.lower() in response_lower]
        if found:
            return {
                "passed": True,
                "reason": f"Found expected words: {found}",
                "matches": found
            }
        return {
            "passed": False,
            "reason": f"None of expected words found: {prompt.expected_contains}",
            "matches": []
        }

    # Creative prompts - just check for non-empty, coherent response
    if len(response.strip()) > 10:
        return {
            "passed": True,
            "reason": "Creative response generated",
            "matches": []
        }

    return {
        "passed": False,
        "reason": "Response too short or empty",
        "matches": []
    }


if __name__ == "__main__":
    # Print summary of prompts
    print("=== Evaluation Prompt Summary ===\n")

    domains = ["math", "english", "history", "coding", "fiction"]
    for domain in domains:
        prompts = get_prompts_by_domain(domain)
        easy = len([p for p in prompts if p.difficulty == "easy"])
        medium = len([p for p in prompts if p.difficulty == "medium"])
        hard = len([p for p in prompts if p.difficulty == "hard"])
        print(f"{domain.upper():12} Easy: {easy}  Medium: {medium}  Hard: {hard}  Total: {len(prompts)}")

    print(f"\n{'TOTAL':12} {len(get_all_prompts())} prompts")
