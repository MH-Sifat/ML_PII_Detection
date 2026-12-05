# CAAC: Context-Aware Adaptive Cascade for Implicit PII Detection

This repository contains the official implementation and reproducibility package for the paper: **"CAAC: A Context-Aware Adaptive Cascade for Real-Time Implicit PII Detection and Privacy Warnings"**.

##  Repository Structure
* `hybrid_detector_v3.py`: The main CAAC detection framework.
* `learned_trigger.py`: MiniLM semantic trigger implementation.
* `retrain_bert_v3.py`: DistilBERT v3 retraining script.
* `calibrate_and_sweep.py`: Platt scaling and threshold sweep.
* `evaluate_hard_benchmark.py`: Evaluation script for the 148-sentence Truly-Hard Benchmark.
* `backend/`: Flask API server.
* `extension/`: Manifest V3 Chrome Extension.
* `hard_benchmark.csv`: The 148-sentence evaluation dataset.

##  Installation
1. Clone this repo: `git clone https://github.com/YourUsername/YourRepoName.git`
2. Create a virtual environment: `python -m venv venv`
3. Activate it: `source venv/bin/activate` (Windows: `.\venv\Scripts\activate`)
4. Install dependencies: `pip install -r requirements.txt`

##  Datasets & Model Weights
Due to size limits, the large datasets and pre-trained model weights are hosted externally:
* **Nemotron-PII Dataset:** [Hugging Face Link]
* **Wikipedia Sentences:** [Hugging Face Link]
* **DistilBERT v3 Weights & Calibrated LR:** [Link to Google Drive / Hugging Face Model Hub]
* **Custom Implicit-PII Dataset:** Included in the paper's Appendix A.

##  Usage
1. Start the Flask server: `python backend/server.py`
2. Load the extension in Chrome: Go to `chrome://extensions/`, enable Developer Mode, click "Load unpacked", and select the `extension/` folder.