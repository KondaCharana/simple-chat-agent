import vertexai
from vertexai.generative_models import GenerativeModel

vertexai.init(location="us-central1")

model = GenerativeModel("gemini-2.5-flash")

SYSTEM_PROMPT = """
You are a helpful and professional conversational AI assistant.
Respond clearly and clearly.
If you don't know something, say you are unsure.
"""

def run(request):
    user_input = request.get("input", "")

    response = model.generate_content(
        [
            {"role": "system", "parts": [SYSTEM_PROMPT]},
            {"role": "user", "parts": [user_input]},
        ],
        generation_config={
            "temperature": 0.7,
            "max_output_tokens": 512,
        },
    )

    return {"output": response.text}
