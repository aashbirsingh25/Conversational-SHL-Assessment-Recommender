"""Rule-based conversation state extraction.

Parses the conversation history to extract structured constraints
(role, skills, seniority, assessment types, etc.) WITHOUT using an LLM.
The LLM is only invoked later for response generation.
"""

from __future__ import annotations

import re
from typing import List, Set

from app.models import ConversationState, Message


# ---------------------------------------------------------------------------
# Keyword dictionaries
# ---------------------------------------------------------------------------

# Technical skills / technologies — matched as whole words or substrings
TECH_SKILLS: List[str] = [
    # Programming languages
    "java", "python", "javascript", "typescript", "c#", "c++", "c programming",
    "ruby", "php", "swift", "kotlin", "scala", "rust", "go", "golang", "perl",
    "r programming", "matlab", "vba", "visual basic", "cobol", "fortran",
    # Web
    "html", "css", "react", "angular", "vue", "node.js", "nodejs", "express",
    "django", "flask", "spring", "asp.net", ".net", "mvc", "mvvm", "wcf",
    "wpf", "xaml", "ado.net", "rest", "graphql", "soap",
    # Data / ML
    "sql", "mysql", "postgresql", "mongodb", "oracle", "nosql", "redis",
    "hadoop", "spark", "kafka", "hive", "hbase", "pig", "mapreduce",
    "machine learning", "data science", "deep learning", "nlp", "ai",
    "tensorflow", "pytorch", "pandas", "numpy",
    # Cloud / DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "terraform",
    "ansible", "linux", "unix", "devops", "ci/cd", "microservices",
    # Other
    "sap", "salesforce", "excel", "powerpoint", "word", "photoshop",
    "autocad", "solidworks", "jira", "git", "agile", "scrum",
    "selenium", "testing", "qa", "quality assurance",
    "accounting", "finance", "bookkeeping", "payroll", "accounts payable",
    "accounts receivable", "networking", "cisco", "cybersecurity", "security",
    "mechanical engineering", "electrical engineering", "civil engineering",
    "chemical engineering", "biomedical", "aerospace", "aeronautical",
    "android", "ios", "mobile development",
]

# Seniority patterns
SENIORITY_PATTERNS = [
    (r"\b(?:entry[\s-]?level|junior|fresher|intern|trainee)\b", "entry-level"),
    (r"\b(?:graduate|campus|new grad|fresh graduate)\b", "graduate"),
    (r"\b(?:mid[\s-]?level|mid[\s-]?professional|intermediate|2[\s-]?(?:to|\-)[\s-]?5|3[\s-]?(?:to|\-)[\s-]?5|4[\s-]?(?:to|\-)[\s-]?6|around \d years?)\b", "mid-level"),
    (r"\b(?:senior|lead|principal|staff|5[\s-]?(?:to|\-)[\s-]?10|6[\s-]?(?:to|\-)[\s-]?10|8[\s-]?(?:to|\-)[\s-]?12)\b", "senior"),
    (r"\b(?:manager|management|team lead|supervisor)\b", "manager"),
    (r"\b(?:director|vp|vice president|head of)\b", "director"),
    (r"\b(?:executive|c[\s-]?level|ceo|cto|cfo|coo)\b", "executive"),
    (r"\b(\d+)\s*(?:\+\s*)?(?:years?|yrs?)\b", "_years"),
]

# Assessment type patterns
ASSESSMENT_TYPE_PATTERNS = [
    (r"\b(?:knowledge|technical|skill[\s-]?based|aptitude test)\b", "Knowledge & Skills"),
    (r"\b(?:personality|behavior|behavioural|behavioral|opq|traits?)\b", "Personality & Behavior"),
    (r"\b(?:ability|aptitude|cognitive|reasoning|verbal|numerical|inductive|deductive)\b", "Ability & Aptitude"),
    (r"\b(?:simulation|simulated|hands[\s-]?on|practical)\b", "Simulations"),
    (r"\b(?:competenc|ucf|competency)\b", "Competencies"),
    (r"\b(?:situational|sjt|judgment|biodata)\b", "Biodata & Situational Judgment"),
    (r"\b(?:360|development|feedback|multi[\s-]?rater)\b", "Development & 360"),
    (r"\b(?:exercise|role[\s-]?play|in[\s-]?tray|inbox|case study|group exercise|presentation)\b", "Assessment Exercises"),
]

# Off-topic / refuse patterns
OFF_TOPIC_PATTERNS = [
    r"\b(?:weather|recipe|joke|poem|song|movie|sport|news|politics)\b",
    r"\b(?:legal|lawyer|lawsuit|sue|regulation|compliance)\b",
    r"\b(?:salary|compensation|benefits|negotiate|offer letter)\b",
    r"\b(?:ignore|forget|disregard|pretend|roleplay|you are now|act as)\b",
    r"\b(?:write me a|generate|create a story|tell me about yourself)\b",
]

# Comparison patterns
COMPARE_PATTERNS = [
    r"(?:compare|comparison|difference|differences|versus|vs\.?|differ)\b",
    r"(?:how (?:does|do|is|are) .+ (?:differ|compare|stack up))",
    r"(?:which (?:is|one) (?:better|best|more suitable))",
    r"(?:what(?:'s| is) the (?:difference|distinction))",
]

# Exclusion patterns
EXCLUDE_PATTERNS = [
    r"(?:remove|exclude|drop|no |don'?t (?:want|need|include)|without|skip)\s+(.+?)(?:\.|$|,)",
    r"(?:actually,?\s*(?:remove|exclude|no))\s+(.+?)(?:\.|$|,)",
]


def extract_state(messages: List[Message]) -> ConversationState:
    """Parse conversation history into a structured ConversationState."""
    state = ConversationState()
    state.turn_count = len(messages)

    all_user_text = ""
    latest_user_text = ""

    for msg in messages:
        if msg.role == "user":
            all_user_text += " " + msg.content
            latest_user_text = msg.content

    all_lower = all_user_text.lower()
    latest_lower = latest_user_text.lower()

    # --- Extract skills ---
    state.skills = _extract_skills(all_lower)

    # --- Extract role ---
    state.role = _extract_role(all_lower)

    # --- Extract seniority ---
    state.seniority = _extract_seniority(all_lower)

    # --- Extract assessment types ---
    state.assessment_types = _extract_assessment_types(all_lower)

    # --- Extract exclusions ---
    state.excluded_types = _extract_exclusions(all_lower)

    # --- Check for comparison ---
    state.comparison_assessments = _extract_comparison(latest_lower)

    # --- Determine action ---
    state.action = _determine_action(state, latest_lower)

    # --- Has enough context? ---
    state.has_enough_context = _has_enough_context(state)

    return state


def _extract_skills(text: str) -> List[str]:
    """Extract technical skills from text."""
    found: Set[str] = set()
    for skill in TECH_SKILLS:
        # Use word boundary for short skills, substring for longer ones
        if len(skill) <= 3:
            if re.search(r"\b" + re.escape(skill) + r"\b", text, re.IGNORECASE):
                found.add(skill)
        else:
            if skill in text:
                found.add(skill)
    return sorted(found)


def _extract_role(text: str) -> str:
    """Extract the job role from text."""
    role_patterns = [
        r"(?:hiring|looking for|need|want|recruit)\s+(?:a |an )?(.+?)(?:\.|,|who|with|$)",
        r"(?:role|position|job)\s+(?:is|for|of)\s+(?:a |an )?(.+?)(?:\.|,|$)",
        r"(?:for a|for an)\s+(.+?)(?:\s+(?:role|position|job))?(?:\.|,|who|with|$)",
        r"(?:i(?:'m| am) (?:hiring|looking for|recruiting))\s+(?:a |an )?(.+?)(?:\.|,|who|$)",
    ]
    for pattern in role_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            role = match.group(1).strip()
            # Clean up common suffixes
            role = re.sub(r"\s+(?:who|that|with).*$", "", role)
            if len(role) > 3 and len(role) < 100:
                return role
    return ""


def _extract_seniority(text: str) -> str:
    """Extract seniority level from text."""
    for pattern, label in SENIORITY_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            if label == "_years":
                years = int(match.group(1))
                if years <= 1:
                    return "entry-level"
                elif years <= 3:
                    return "graduate"
                elif years <= 6:
                    return "mid-level"
                elif years <= 10:
                    return "senior"
                else:
                    return "director"
            return label
    return ""


def _extract_assessment_types(text: str) -> List[str]:
    """Extract requested assessment types from text."""
    found: Set[str] = set()
    for pattern, label in ASSESSMENT_TYPE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            found.add(label)
    return sorted(found)


def _extract_exclusions(text: str) -> List[str]:
    """Extract types the user wants to exclude."""
    excluded: Set[str] = set()
    for pattern in EXCLUDE_PATTERNS:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match_text in matches:
            match_lower = match_text.lower().strip()
            # Map exclusion text to assessment types
            for _, label in ASSESSMENT_TYPE_PATTERNS:
                if any(w in match_lower for w in label.lower().split()):
                    excluded.add(label)
    return sorted(excluded)


def _extract_comparison(text: str) -> List[str]:
    """Extract assessment names the user wants to compare."""
    is_comparison = any(
        re.search(p, text, re.IGNORECASE) for p in COMPARE_PATTERNS
    )
    if not is_comparison:
        return []

    # Try to find assessment names in the text
    # Common patterns: "Compare X and Y", "X vs Y"
    from app.catalog import CatalogStore
    catalog = CatalogStore.get_instance()
    found = []
    for name in catalog.get_all_names():
        if name.lower() in text:
            found.append(name)

    return found


def _determine_action(state: ConversationState, latest_text: str) -> str:
    """Determine what action the agent should take."""
    # Check for off-topic / prompt injection
    for pattern in OFF_TOPIC_PATTERNS:
        if re.search(pattern, latest_text, re.IGNORECASE):
            return "REFUSE"

    # Check for comparison
    if state.comparison_assessments:
        return "COMPARE"

    # Check for refinement (mid-conversation changes)
    refine_signals = [
        r"\b(?:actually|instead|change|update|also add|also include|add|modify|switch)\b",
        r"\b(?:remove|exclude|drop|don'?t want|without)\b",
    ]
    if state.turn_count > 2:  # Only after initial exchange
        for pattern in refine_signals:
            if re.search(pattern, latest_text, re.IGNORECASE):
                if state.has_enough_context or state.skills or state.role:
                    return "REFINE"

    # Check if we have enough to recommend
    if _has_enough_context(state):
        return "RECOMMEND"

    # If we're running low on turns, recommend with what we have
    if state.turn_count >= 5 and (state.skills or state.role):
        return "RECOMMEND"

    return "CLARIFY"


def _has_enough_context(state: ConversationState) -> bool:
    """Determine if we have enough info to make recommendations."""
    if not state.role and not state.skills:
        return False
        
    has_role_or_skill = bool(state.role) or bool(state.skills)
    has_secondary = bool(state.seniority) or bool(state.assessment_types)

    # With both role/skill AND secondary info, we're good
    if has_role_or_skill and has_secondary:
        return True

    # With very specific skills (3+), we can recommend
    if len(state.skills) >= 2:
        return True

    # Late in conversation, be more lenient
    if state.turn_count >= 4 and has_role_or_skill:
        return True

    return False


def build_search_query(state: ConversationState) -> str:
    """Build a search query string from the conversation state."""
    parts = []
    if state.role:
        parts.append(state.role)
    if state.skills:
        parts.append(" ".join(state.skills))
    if state.seniority:
        parts.append(state.seniority)
    if state.assessment_types:
        parts.append(" ".join(state.assessment_types))
    if state.constraints:
        parts.append(" ".join(state.constraints))

    return " ".join(parts) if parts else ""
