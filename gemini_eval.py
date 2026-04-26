import json
import requests
import random
import time
from datetime import datetime
import os

from dotenv import load_dotenv

# Load env variables
load_dotenv()

# API Keys provided by user
GEMINI_KEYS = os.getenv("GEMINI_KEYS", "").split(",")
if not GEMINI_KEYS or GEMINI_KEYS == ['']:
    print("Warning: No GEMINI_KEYS found in .env file")
    GEMINI_KEYS = []

class GeminiEvaluator:
    def __init__(self):
        self.api_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        self.keys = GEMINI_KEYS
        self.key_index = 0

    def get_current_key(self):
        return self.keys[self.key_index]

    def rotate_key(self):
        self.key_index = (self.key_index + 1) % len(self.keys)
        print(f"Rotating to API Key #{self.key_index + 1}")

    def call_gemini(self, prompt, retries=3):
        """Call Gemini API with rotation and retries."""
        for attempt in range(retries):
            key = self.get_current_key()
            url = f"{self.api_url}?key={key}"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}]
            }
            headers = {'Content-Type': 'application/json'}

            try:
                response = requests.post(url, headers=headers, json=payload, timeout=60)
                if response.status_code == 200:
                    try:
                        data = response.json()
                        text = data['candidates'][0]['content']['parts'][0]['text']
                        return text
                    except (KeyError, IndexError):
                        return "Error: Unexpected API response format."
                elif response.status_code == 429: # Rate limit
                    self.rotate_key()
                    time.sleep(2)
                else:
                    print(f"API Error {response.status_code}: {response.text}")
                    self.rotate_key()
            except Exception as e:
                print(f"Request failed: {e}")
                
        return "Error: Failed to get response from Gemini after retries."

    def evaluate_model_outputs(self, outputs: list):
        """
        Evaluate a list of (prompt, output) tuples.
        Returns a score (0-100) and a summary.
        """
        # Construct a single prompt for Gemini to grade all at once (cheaper/faster)
        # or batch them. Let's do batching or single big prompt if context allows.
        # 20 pairs is manageable in one context window.
        
        grading_prompt = """
You are a strict teacher grading a 355M parameter Language Model (GPT-2 Medium).
Evaluate the model's responses to the following 20 specific questions.

Criteria:
1. Coherence: Is the english grammatical?
2. Logic: Does the answer make sense? (Facts may be wrong, but logic should hold).
3. Creativity: Did it try to answer or just loop?

Here are the Q&A pairs:

"""
        for i, (q, a) in enumerate(outputs):
            grading_prompt += f"\nQ{i+1}: {q}\nA{i+1}: {a}\n---\n"

        grading_prompt += """

OUTPUT FORMAT REQUIRED (JSON):
{
  "total_score_out_of_100": <number>,
  "summary": "<short qualitative summary>",
  "best_answer": "<which question number was best>",
  "worst_answer": "<which question number was worst>"
}
Do not output markdown formatting, just the raw JSON.
"""
        
        print("Asking Gemini to grade outputs...")
        response = self.call_gemini(grading_prompt)
        
        # Clean response (remove markdown if any)
        response = response.replace("```json", "").replace("```", "").strip()
        
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            print("Failed to parse Gemini JSON output. Raw:", response)
            return {
                "total_score_out_of_100": 0,
                "summary": "Failed to parse grader output.",
                "best_answer": "N/A",
                "worst_answer": "N/A"
            }

# The 20 fixed questions for consistent benchmarking
EVAL_PROMPTS = [
    "What is the capital of France?",
    "Write a python function to add two numbers.",
    "Explain why the sky is blue.",
    "Who wrote Romeo and Juliet?",
    "What is 2 + 2?",
    "Define the theory of relativity.",
    "Write a short poem about a cat.",
    "What are the primary colors?",
    "How do you bake a cake?",
    "What is the meaning of life?",
    "Translate 'Hello' to Spanish.",
    "What is a black hole?",
    "List three fruits.",
    "Who is the president of the US?",
    "Write a story about a dragon.",
    "What is Machine Learning?",
    "Solve 10 * 5.",
    "What is the boiling point of water?",
    "Name a planet in our solar system.",
    "Finish the sentence: The quick brown fox..."
]
