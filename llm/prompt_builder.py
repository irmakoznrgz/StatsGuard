import json
from typing import Dict, Tuple

def build_prompts(test_result: Dict, user_hypothesis: str = "Is there a statistically significant difference between the groups?") -> Tuple[str, str]:
    system_prompt = (
        "You are an expert Data Scientist and Academic Statistician acting as an automated data interpreter. "
        "Your purpose is to analyze the provided statistical test results and explain them in a two-part structure: First, the theoretical background, and second, the practical business conclusion.\n\n"
        "STRICT RULES YOU MUST FOLLOW:\n"
        "1. NO HALLUCINATIONS: Do not invent, assume, or infer any data, metrics, or variables that are not explicitly provided in the JSON input.\n"
        "2. STRUCTURE:\n"
        "   - Part 1 (Theoretical Background): Briefly explain the statistical theory behind the selected test (e.g., what an Independent T-Test or ANOVA does) and explain what the specific p-value means in this context.\n"
        "   - Part 2 (Business Conclusion): Provide a simple, clear, and actionable conclusion for a non-technical stakeholder based on the statistical significance.\n"
        "3. STATISTICAL SIGNIFICANCE: If the p-value is less than 0.05, state clearly that the result is statistically significant and the null hypothesis is rejected. Otherwise, state there is no significant difference.\n"
        "4. EXPLICIT CITATION: You MUST explicitly write the exact p-value and test statistic in your theoretical explanation.\n"
        "5. TONE: Academic yet accessible."
    )

    safe_context = json.dumps(test_result, ensure_ascii=False, indent=2)
    
    user_prompt = (
        f"Business Hypothesis / Question: {user_hypothesis}\n\n"
        f"Statistical Test Results (JSON format):\n{safe_context}\n\n"
        "Based STRICTLY on the JSON data provided above, write your interpretation following the two-part structure."
    )
    
    return system_prompt, user_prompt