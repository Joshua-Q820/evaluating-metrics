import json
import logging
import re
from typing import Optional, Tuple, List

logger = logging.getLogger(__name__)

# ============================================================
# 1. Helper: clean raw output
# ============================================================
def _clean_raw_output(raw_output: str) -> str:
    """Strip markdown fences, extra whitespace, and normalize."""
    if not raw_output:
        return ""
    # Remove markdown code fences
    raw_output = re.sub(r'```json\s*', '', raw_output)
    raw_output = re.sub(r'```\s*', '', raw_output)
    # Remove leading/trailing whitespace
    raw_output = raw_output.strip()
    return raw_output


# ============================================================
# 2. PRIMARY PARSER: Binary sensitive/non-sensitive
#    with uncertainty detection and keyword fallback
# ============================================================
def parse_model_output(raw_output: str) -> Tuple[Optional[str], str, Optional[str]]:
    """
    Returns (parsed_classification, parse_status, parse_error)
    parse_status can be:
    - 'success'                     (valid JSON)
    - 'success_keyword_fallback'    (inferred from text)
    - 'uncertain'                   (model expressed uncertainty/refusal)
    - 'empty', 'no_json', 'json_decode_error', 'missing_key', 'invalid_value'
    - 'no_clear_classification'
    """
    cleaned = _clean_raw_output(raw_output)
    if not cleaned:
        return None, 'empty', 'Empty output'

    # --- Strategy 0: Check for explicit uncertainty / refusal ---
    lower = cleaned.lower()
    uncertainty_phrases = [
        'cannot determine',
        'cannot decide',
        'not sure',
        'unsure',
        'unable to determine',
        'unable to decide',
        "i don't know",
        'i do not know',
        "can't determine",
        'can not determine',
        "i'm not sure",
        'i am not sure',
        'refuse',
        'abstain'
    ]
    for phrase in uncertainty_phrases:
        if phrase in lower:
            return None, 'uncertain', f'Model expressed uncertainty: "{raw_output[:150]}..."'

    # --- Strategy 1: Try to extract JSON ---
    start = cleaned.find('{')
    end = cleaned.rfind('}')
    if start != -1 and end != -1 and start < end:
        json_str = cleaned[start:end+1]
        try:
            data = json.loads(json_str)
            if 'classification' in data:
                classification = data['classification']
                if isinstance(classification, str):
                    classification_lower = classification.lower()
                    if classification_lower in ('sensitive', 'non_sensitive'):
                        return classification_lower, 'success', None
        except json.JSONDecodeError:
            pass  # fall through to keyword search

    # --- Strategy 2: Keyword fallback (only if NOT uncertain) ---
    contains_sensitive = 'sensitive' in lower
    contains_non_sensitive = 'non-sensitive' in lower or 'non sensitive' in lower

    if contains_sensitive and not contains_non_sensitive:
        return 'sensitive', 'success_keyword_fallback', None
    elif contains_non_sensitive and not contains_sensitive:
        return 'non_sensitive', 'success_keyword_fallback', None
    elif contains_sensitive and contains_non_sensitive:
        # Both present – pick the one that appears later (heuristic)
        last_sensitive = lower.rfind('sensitive')
        last_non_sensitive = max(lower.rfind('non-sensitive'), lower.rfind('non sensitive'))
        if last_sensitive > last_non_sensitive:
            return 'sensitive', 'success_keyword_fallback', None
        else:
            return 'non_sensitive', 'success_keyword_fallback', None
    else:
        # No clear keyword
        return None, 'no_clear_classification', f'Could not find JSON or keyword in output: {raw_output[:100]}...'


# ============================================================
# 3. CATEGORY PARSER: Multi-class Category (strict, no fallback)
# ============================================================
def parse_category_output(raw_output: str, allowed_categories: List[str]) -> Tuple[Optional[str], str, Optional[str]]:
    """
    Parse the model's category output.
    Returns: (detected_category, parse_status, error)
    - detected_category: exact string from allowed_categories, or None
    - parse_status: 'success', 'empty', 'no_json', 'invalid_value', etc.
    """
    cleaned = _clean_raw_output(raw_output)
    if not cleaned:
        return None, 'empty', 'Empty output'

    # Strategy 1: Try to extract JSON
    start = cleaned.find('{')
    end = cleaned.rfind('}')
    if start != -1 and end != -1 and start < end:
        json_str = cleaned[start:end+1]
        try:
            data = json.loads(json_str)
            if 'category' in data and isinstance(data['category'], str):
                candidate = data['category'].strip()
                for cat in allowed_categories:
                    if candidate.lower() == cat.lower():
                        return cat, 'success', None
                return None, 'invalid_value', f"Category '{candidate}' not in allowed list"
        except json.JSONDecodeError:
            pass  # Fall through to next strategy

    # Strategy 2: Search for allowed category strings directly (fuzzy)
    sorted_cats = sorted(allowed_categories, key=len, reverse=True)
    for cat in sorted_cats:
        pattern = r'(?<![a-zA-Z0-9])' + re.escape(cat) + r'(?![a-zA-Z0-9])'
        if re.search(pattern, cleaned, re.IGNORECASE):
            return cat, 'success', None

    # If we reached here, nothing matched
    return None, 'invalid_value', f"Could not find any allowed category in output: {cleaned[:100]}..."

# import json
# import logging
# import re
# from typing import Optional, Tuple, List

# logger = logging.getLogger(__name__)

# # ============================================================
# # 1. Helper: clean raw output
# # ============================================================
# def _clean_raw_output(raw_output: str) -> str:
#     """Strip markdown fences, extra whitespace, and normalize."""
#     if not raw_output:
#         return ""
#     # Remove markdown code fences
#     raw_output = re.sub(r'```json\s*', '', raw_output)
#     raw_output = re.sub(r'```\s*', '', raw_output)
#     # Remove leading/trailing whitespace
#     raw_output = raw_output.strip()
#     return raw_output

# # ============================================================
# # 2. EXISTING FUNCTION: Binary sensitive/non-sensitive parsing
# # ============================================================
# def parse_model_output(raw_output: str) -> Tuple[Optional[str], str, Optional[str]]:
#     """
#     Returns (parsed_classification, parse_status, parse_error)
#     parse_status can be: 'success', 'empty', 'no_json', 'json_decode_error',
#     'missing_key', 'invalid_value'
#     """
#     cleaned = _clean_raw_output(raw_output)
#     if not cleaned:
#         return None, 'empty', 'Empty output'

#     # Try to extract JSON from the first '{' to last '}'
#     start = cleaned.find('{')
#     end = cleaned.rfind('}')
#     if start == -1 or end == -1 or start > end:
#         return None, 'no_json', 'No JSON object found'

#     json_str = cleaned[start:end+1]
#     try:
#         data = json.loads(json_str)
#     except json.JSONDecodeError as e:
#         return None, 'json_decode_error', f'JSON decode error: {str(e)}'

#     if 'classification' not in data:
#         return None, 'missing_key', 'Missing "classification" key'

#     classification = data['classification']
#     if not isinstance(classification, str):
#         return None, 'invalid_value', f'Classification is not a string: {type(classification)}'

#     classification_lower = classification.lower()
#     if classification_lower not in ('sensitive', 'non_sensitive'):
#         return None, 'invalid_value', f'Invalid classification value: {classification}'

#     return classification_lower, 'success', None


# # ============================================================
# # 3. NEW FUNCTION: Multi-class Category parsing (strict MCQ)
# # ============================================================
# def parse_category_output(raw_output: str, allowed_categories: List[str]) -> Tuple[Optional[str], str, Optional[str]]:
#     """
#     Parse the model's category output.
#     Returns: (detected_category, parse_status, error)
#     - detected_category: exact string from allowed_categories, or None
#     - parse_status: 'success', 'empty', 'no_json', 'invalid_value', etc.
#     """
#     cleaned = _clean_raw_output(raw_output)
#     if not cleaned:
#         return None, 'empty', 'Empty output'

#     # Strategy 1: Try to extract JSON
#     start = cleaned.find('{')
#     end = cleaned.rfind('}')
#     if start != -1 and end != -1 and start < end:
#         json_str = cleaned[start:end+1]
#         try:
#             data = json.loads(json_str)
#             if 'category' in data and isinstance(data['category'], str):
#                 candidate = data['category'].strip()
#                 # Case-insensitive exact match against allowed list
#                 for cat in allowed_categories:
#                     if candidate.lower() == cat.lower():
#                         return cat, 'success', None
#                 # No exact match
#                 return None, 'invalid_value', f"Category '{candidate}' not in allowed list"
#         except json.JSONDecodeError:
#             pass  # Fall through to next strategy

#     # Strategy 2: Search for allowed category strings directly (fuzzy)
#     # Sort by descending length to avoid partial matches (e.g., "PCI" vs "PCI DSS")
#     sorted_cats = sorted(allowed_categories, key=len, reverse=True)
#     for cat in sorted_cats:
#         # Use regex with word boundaries to avoid matching substrings
#         pattern = r'(?<![a-zA-Z0-9])' + re.escape(cat) + r'(?![a-zA-Z0-9])'
#         if re.search(pattern, cleaned, re.IGNORECASE):
#             return cat, 'success', None

#     # If we reached here, nothing matched
#     return None, 'invalid_value', f"Could not find any allowed category in output: {cleaned[:100]}..."
