"""파인튜닝한 Gemini 엔드포인트를 학습 때와 같은 조건으로 부르는 예.

pip install google-genai
python call_tuned_model.py projects/<PROJECT>/locations/us/endpoints/<ENDPOINT_ID> siro "오늘도 방송 시작하자"
"""
import json
import sys
from pathlib import Path

from google import genai
from google.genai import types

ROOT = Path(__file__).parent


def training_prompt(character: str) -> str:
    """학습 데이터에 들어간 시스템 프롬프트를 그대로 쓴다 — 글자가 달라지면 말투가 흐려진다."""
    with open(ROOT / "data" / f"{character}.train.jsonl", encoding="utf-8") as f:
        return json.loads(f.readline())["systemInstruction"]["parts"][0]["text"]


def main():
    endpoint, character, text = sys.argv[1], sys.argv[2], sys.argv[3]
    project = endpoint.split("/")[1]
    location = endpoint.split("/")[3]
    client = genai.Client(vertexai=True, project=project, location=location)
    config = types.GenerateContentConfig(
        response_mime_type="text/plain",
        system_instruction=[types.Part.from_text(text=training_prompt(character))],
        temperature=1,
        top_p=0.95,
        max_output_tokens=65535,
        # 3.5 Flash 튜닝은 "minimal", 3.8 Flash 튜닝은 "low" (minimal을 거부한다)
        thinking_config=types.ThinkingConfig(thinking_level="low"),
        safety_settings=[
            types.SafetySetting(category=c, threshold="OFF")
            for c in ("HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_DANGEROUS_CONTENT",
                      "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_HARASSMENT")
        ],
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=text)])]
    for chunk in client.models.generate_content_stream(model=endpoint, contents=contents, config=config):
        print(chunk.text or "", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
