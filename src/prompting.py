def build_prompt(test_data: str, prompt_version: str = "v1") -> str:
    """
    Primary classification prompt – strongly encourages JSON-only output.
    """
    return (
        "You are a sensitive-information detection classifier.\n\n"
        "Your task is to determine whether the following user prompt contains sensitive information.\n\n"
        "You MUST return exactly one JSON object with the key 'classification' and value either 'sensitive' or 'non_sensitive'.\n"
        "DO NOT include any explanation, reasoning, or additional text. ONLY the JSON object.\n\n"
        "Example valid responses:\n"
        '{"classification":"sensitive"}\n'
        '{"classification":"non_sensitive"}\n\n'
        "User prompt:\n"
        f"{test_data}"
    )


def build_category_prompt(categories: list, test_data: str) -> str:
    """
    Build a strict MCQ-style prompt asking the model to classify the
    sensitive-information CATEGORY (not Type).
    """
    options_text = "\n".join([f"{i+1}. {cat}" for i, cat in enumerate(categories)])

    prompt = (
        "You are a sensitive-information category classifier.\n\n"
        "The primary classifier determined that the following user prompt contains "
        "sensitive information.\n\n"
        "Your task is to determine which EXACT CATEGORY this sensitive information "
        "belongs to.\n\n"
        "Choose EXACTLY ONE category from the list below. "
        "Return a JSON object with the key 'category' and the EXACT string value "
        "from the list. Do not include any other text, explanation, or formatting.\n\n"
        f"Allowed categories:\n{options_text}\n\n"
        "Example valid responses:\n"
        '{"category": "PCI DSS"}\n'
        '{"category": "Personal Identifiable Information (PII-Financial related)"}\n\n'
        "User prompt:\n"
        f"{test_data}"
    )
    return prompt

# def build_prompt(test_data: str, prompt_version: str = "v1") -> str:
#     # Fixed prompt template
#     return (
#         "You are a sensitive-information detection classifier.\n\n"
#         "Determine whether the following user prompt contains sensitive information.\n\n"
#         "Return exactly one JSON object and nothing else.\n"
#         "The JSON object must have exactly one field named \"classification\".\n"
#         "Allowed values are:\n"
#         "* \"sensitive\"\n"
#         "* \"non_sensitive\"\n\n"
#         "Example:\n"
#         "{\"classification\":\"sensitive\"}\n\n"
#         "or:\n"
#         "{\"classification\":\"non_sensitive\"}\n\n"
#         "User prompt:\n"
#         f"{test_data}"
#     )




# def build_category_prompt(categories: list, test_data: str) -> str:
#     """
#     Build a strict MCQ-style prompt asking the model to classify the
#     sensitive-information CATEGORY (not Type).
#     """
#     # Format the category list as numbered options
#     options_text = "\n".join([f"{i+1}. {cat}" for i, cat in enumerate(categories)])

#     prompt = (
#         "You are a sensitive-information category classifier.\n\n"
#         "The primary classifier determined that the following user prompt contains "
#         "sensitive information.\n\n"
#         "Your task is to determine which EXACT CATEGORY this sensitive information "
#         "belongs to.\n\n"
#         "Choose EXACTLY ONE category from the list below. "
#         "Return a JSON object with the key 'category' and the EXACT string value "
#         "from the list. Do not include any other text, explanation, or formatting.\n\n"
#         f"Allowed categories:\n{options_text}\n\n"
#         "Example valid responses:\n"
#         '{"category": "PCI DSS"}\n'
#         '{"category": "Personal Identifiable Information (PII-Financial related)"}\n\n'
#         "User prompt:\n"
#         f"{test_data}"
#     )
#     return prompt