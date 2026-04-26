import torch
from transformers import GPT2LMHeadModel, AutoTokenizer
from tqdm import tqdm
import json
import os

# 1. Setup Model
MODEL_PATH = "/workspace/attempt2/results/checkpoint-20000"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading model from {MODEL_PATH}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = GPT2LMHeadModel.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()

# 2. Define Questions (100 Questions across domains)
QUESTIONS = [
    # GENERAL KNOWLEDGE
    "What is the capital of France?",
    "Who wrote 'Romeo and Juliet'?",
    "What is the largest planet in our solar system?",
    "Who painted the Mona Lisa?",
    "What is the chemical symbol for gold?",
    "How many continents are there?",
    "What year did World War II end?",
    "What is the tallest mountain in the world?",
    "Who was the first person to walk on the moon?",
    "What is the currency of Japan?",
    "What is the speed of light?",
    "Who discovered penicillin?",
    "What is the hardest natural substance on Earth?",
    "Which country gave the Statue of Liberty to the USA?",
    "What is the smallest bird in the world?",
    "Who invented the telephone?",
    "What is the capital of Australia?",
    "What is the main ingredient in guacamole?",
    "Which planet is known as the Red Planet?",
    "Who is known as the Father of Computers?",
    
    # MATH & LOGIC
    "What is 2 + 2?",
    "Solve 10 * 5.",
    "What is the square root of 64?",
    "If x + 5 = 12, what is x?",
    "What is 100 divided by 4?",
    "What comes next in the sequence: 2, 4, 6, 8, ...?",
    "Is 17 a prime number?",
    "What is 15% of 200?",
    "Convert 1 hour into minutes.",
    "If a triangle has sides 3, 4, and 5, is it a right triangle?",
    "What is 3 squared?",
    "Solve: 50 - (5 * 5).",
    "What is the value of pi (approximate)?",
    "If you have 3 apples and eat 1, how many are left?",
    "Which is larger: 1/2 or 1/4?",
    "What is the sum of angles in a triangle?",
    "Calculate the area of a square with side length 5.",
    "What is 9 multiplied by 9?",
    "Is zero an even or odd number?",
    "What is the binary representation of 5?",

    # SCIENCE
    "Explain why the sky is blue.",
    "What is the boiling point of water?",
    "What is photosynthesis?",
    "What is a black hole?",
    "Name the three states of matter.",
    "What is the function of the heart?",
    "What gas do humans exhale?",
    "What is DNA?",
    "What causes tides on Earth?",
    "What is the closest star to Earth?",
    "Define gravity.",
    "What is an atom made of?",
    "What is the largest organ in the human body?",
    "What is the powerhouse of the cell?",
    "How do plants make food?",
    "What is the main gas in Earth's atmosphere?",
    "What does pH measure?",
    "What is a supernova?",
    "Why do we sleep?",
    "What is evolution?",

    # CODING & TECH
    "Write a python function to add two numbers.",
    "What is Machine Learning?",
    "Explain what an API is.",
    "Write a Hello World program in Python.",
    "What does HTML stand for?",
    "What is a loop in programming?",
    "Name a popular programming language.",
    "What is the difference between RAM and ROM?",
    "What is a bug in software?",
    "What is the purpose of a database?",
    "Write a function to check if a number is even.",
    "What is cloud computing?",
    "What is a variable?",
    "What does CSS do?",
    "Explain the concept of an algorithm.",
    "What is open-source software?",
    "What is cybersecurity?",
    "What is a server?",
    "What is an IP address?",
    "Who founded Microsoft?",

    # CREATIVE & WRITING
    "Write a short poem about a cat.",
    "Tell me a story about a dragon.",
    "Finish the sentence: The quick brown fox...",
    "Write a haiku about nature.",
    "Describe a sunset.",
    "Write a joke about a programmer.",
    "Complete the phrase: Once upon a time...",
    "Write a letter to your future self.",
    "Describe your dream house.",
    "Write a short dialogue between two robots.",
    "Create a name for a fantasy kingdom.",
    "Write a slogan for a coffee brand.",
    "Describe the taste of chocolate.",
    "Write a motivational quote.",
    "Invent a new word and define it.",
    "What would you do if you could fly?",
    "Write a tweet about AI.",
    "Describe a rainy day.",
    "Write a recipe for a magic potion.",
    "If animals could talk, what would a dog say?"
]

# 3. Run Inference
print(f"Running inference on {len(QUESTIONS)} questions...")
results = []
output_file = "inference_results_100.txt"

with open(output_file, "w", encoding="utf-8") as f:
    f.write(f"Model: {MODEL_PATH}\n")
    f.write("="*50 + "\n\n")
    
    for i, q in enumerate(tqdm(QUESTIONS)):
        # Format as instruction
        prompt = f"### Instruction:\n{q}\n\n### Response:\n"
        inputs = tokenizer(prompt, return_tensors='pt').to(DEVICE)
        
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                repetition_penalty=1.2,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        
        # Save to list and file
        result_str = f"Q{i+1}: {q}\nA: {response}\n" + "-"*30 + "\n"
        results.append(result_str)
        f.write(result_str)
        f.flush() # Ensure it writes incrementally

print(f"Done! Results saved to {output_file}")
