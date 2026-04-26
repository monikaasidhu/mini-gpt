# MiniGPT Project

**Principal Investigator:** Noob Coder

This project explores the limits of small language models (GPT-2 architecture) using a 3-stage **Curriculum Learning** strategy: **Literacy → Knowledge → Reasoning**.

---

## 🛠️ Getting Started (New User Setup)

### 1. **Clone and Install**
```bash
# Clone the repository
git clone https://github.com/thenoobcoder001/minigpt
cd minigpt

# Create and activate virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

# Install dependencies
pip install torch transformers datasets accelerate python-dotenv tqdm
```

### 2. **Configure Environment**
Create a `.env` file in the root directory (use the template below):
```text
ENV=DEV             # Set to 'PROD' when moving to RunPod
GEMINI_KEYS=xxx     # Your Google AI API key for evaluation

# Samples to fetch (set to 0 for full dataset)
# Range Recommendation: 10,000 - 50,000 for sensible results in DEV
SAMPLES_ENGLISH=50000     # Range: 10k-1M+  | Actual: ~1.8M
SAMPLES_INSTRUCT=20000    # Range: 5k-50k   | Actual: 52k
SAMPLES_WIKIPEDIA=50000   # Range: 10k-1M+  | Actual: ~6.4M
SAMPLES_MATH=7400         # Range: 1k-7.5k  | Actual: 7.5k
SAMPLES_REASONING=20000   # Range: 5k-50k   | Actual: 51.7k
SAMPLES_LOGIC=5000        # Range: 1k-9.7k  | Actual: 9.7k
```

---

## 💻 Workflow 1: Local Development (DEV)
*Target Hardware: 4GB VRAM (e.g., Laptop / RTX 3050)*

In `DEV` mode, the model is automatically scaled down to ~30M parameters and training steps are shortened to ensure the pipeline can be tested on consumer hardware.

1. **Prepare Tiny Dataset:**
   ```bash
   python scripts/prepare_3stage_curriculum.py
   ```
2. **Run Dev Training:**
   ```bash
   python train.py
   ```
3. **Verify locally:** Check `logs/pretraining.log` and the sample outputs printed during data prep.

---

## 🚀 Workflow 2: RunPod Deployment (PROD)
*Target Hardware: 24GB VRAM (e.g., RTX 4090 / A6000)*

When ready for the full experiment, switch to `PROD` mode to train the full 355M parameter model.

1. **Update `.env` Settings:**
   - Change `ENV=PROD`
   - Set all sample counts to `0` (or target production values like `1000000`).
2. **Prepare Full Dataset:**
   ```bash
   python scripts/prepare_3stage_curriculum.py
   ```
3. **Run Production Training:**
   ```bash
   # It is recommended to use nohup for long runs
   nohup python train.py > logs/finetune_nohup.log 2>&1 &
   ```
4. **Fine-Tuning & Evaluation:**
   ```bash
   python finetune.py
   python run_inference_100.py
   ```

---

## 📊 Results & Documentation

*   **Final Inference Results:** [inference_results_100.txt](https://github.com/thenoobcoder001/minigpt/blob/main/inference_results_100.txt)
*   **Deep Research Report:** [Final_report.md](https://github.com/thenoobcoder001/minigpt/blob/main/Final_report.md)
*   **Project Summary:** [PROJECT_SUMMARY_REPORT.md](https://github.com/thenoobcoder001/minigpt/blob/main/PROJECT_SUMMARY_REPORT.md)

---

## 📂 File Structure

```
.
├── config.py                    # Environment-aware hyperparams (DEV/PROD)
├── train.py                     # 3-Stage Pre-training loop
├── finetune.py                  # Instruction fine-tuning
├── run_inference_100.py         # Benchmark script
├── .env                         # Central configuration
├── scripts/
│   ├── prepare_3stage_curriculum.py  # Flexible data aggregator
├── data/                        # Processed training data
├── results_pretrain/            # Model checkpoints
└── logs/                        # Training logs
```
