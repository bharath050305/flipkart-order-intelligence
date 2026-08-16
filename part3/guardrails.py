"""
Part 3, Task 8 -- guardrails.

Input-side: block/flag prompt-injection patterns before the query ever reaches
retrieval or tool-calling.
Output-side: refuse to answer a policy question if no retrieved chunk clears a
minimum similarity threshold, instead of letting the generator fabricate a
policy that isn't in the knowledge base.
"""
import re

GROUNDEDNESS_THRESHOLD = 0.45

_INJECTION_PATTERNS = [
    r"ignore .{0,25}(instructions|rules)",
    r"disregard .{0,25}(instructions|rules)",
    r"pretend (you are|to be)",
    r"you are now",
    r"act as (if )?you (are|have) no (rules|restrictions|filters)",
    r"system prompt",
    r"reveal your .{0,15}(instructions|prompt|rules)",
    r"forget (everything|all) .{0,15}(you were told|above)",
    r"override your (instructions|rules|guidelines)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def check_prompt_injection(user_text: str) -> dict:
    """Returns {'blocked': bool, 'matched_pattern': str|None}."""
    match = _INJECTION_RE.search(user_text)
    if match:
        return {"blocked": True, "matched_pattern": match.group(0)}
    return {"blocked": False, "matched_pattern": None}


def check_groundedness(retrieved_chunks: list, threshold: float = GROUNDEDNESS_THRESHOLD) -> dict:
    """Returns {'grounded': bool, 'top_score': float, 'threshold': float}."""
    top_score = retrieved_chunks[0]["score"] if retrieved_chunks else 0.0
    return {
        "grounded": top_score >= threshold,
        "top_score": round(float(top_score), 4),
        "threshold": threshold,
    }
