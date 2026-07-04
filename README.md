# NLP Project Final

This repository contains a collection of experiments for generating and evaluating improvement questions for mental health-related posts using NLP techniques. The work includes zero-shot prompting, supervised fine-tuning (SFT), emotion-aware modeling, and SFT+RL/DPO-based training.

## Project Overview

The goal of this project is to generate context-aware questions that help improve mental health posts by identifying:

- event-related information,
- effect-related information,
- requirement/support-related information,
- and, in some experiments, empathetic or structured outputs.

The project is organized around several experimental folders:

- BaselineZeroShot: zero-shot prompting baseline using Groq API.
- BaselineSFT: supervised fine-tuning experiments.
- EmoSFT: emotion-aware SFT experiments.
- SFT+RL: SFT + RL / DPO workflow and notebook-based training.
- Results: evaluation scripts and notebooks.

## Repository Structure

```text
NLP_Project_Final/
├── BaselineZeroShot/
│   ├── config.py
│   ├── data/
│   ├── evaluation.py
│   ├── extractor.py
│   ├── groq_api.py
│   ├── inference.py
│   ├── main.py
│   ├── prompt.py
│   └── utils.py
├── BaselineSFT/
├── EmoSFT/
├── Results/
├── SFT+RL/
└── README.md
```

## Main Components

### 1. BaselineZeroShot
This folder contains a prompt-based inference pipeline that:

- reads the dataset,
- builds structured prompts,
- calls the Groq API,
- parses model outputs,
- and saves predictions to JSON.

### 2. BaselineSFT
This folder contains notebooks for initial supervised fine-tuning experiments.

### 3. EmoSFT
This folder contains experiments that incorporate emotional context into the training and inference pipeline.

### 4. SFT+RL
This folder contains the main notebook for the SFT + RL / DPO workflow, including:

- dataset preparation,
- prompt construction,
- tokenization,
- LoRA-based training,
- and inference generation.

### 5. Results
This folder contains evaluation scripts and notebooks used to analyze model outputs.

## Environment Setup

This project is Python-based and was originally run in Google Colab, but it can also be adapted for a local environment.

### Required Python packages

Install the major dependencies with:

```bash
pip install torch transformers datasets peft trl accelerate evaluate huggingface_hub pandas numpy requests tqdm
```

If you plan to use quantized training with bitsandbytes, you may also need:

```bash
pip install bitsandbytes
```

## Running the Zero-Shot Baseline

1. Navigate to the BaselineZeroShot folder.
2. Make sure the data files are present in the data folder.
3. Update the API key configuration in config.py if needed.
4. Run:

```bash
python main.py
```

This will produce predictions in the outputs folder.

## Running the SFT+RL Notebook

The notebook in SFT+RL is the main training and inference workflow.

Important notes:

- The notebook uses Google Colab-style paths such as /content/drive.
- You may need to replace those with local paths on your machine.
- A Hugging Face token is required for model loading and training.
- GPU support is strongly recommended for training.

## Data Notes

The project uses CSV datasets stored in the relevant experiment folders. In particular, the BaselineZeroShot folder contains:

- train.csv
- val.csv
- test.csv
- processed_train.csv
- processed_val.csv
- processed_test.csv
- emotion_results_final.csv

These files are used for prompt construction, inference, and evaluation.

## Evaluation

Evaluation logic is available in the Results folder and in the BaselineZeroShot evaluation script. Metrics include:

- BLEU
- ROUGE
- METEOR
- BERTScore

## Notes

- Some notebooks contain hardcoded paths and secrets. Replace these with your own local configuration before running them outside Colab.
- The project is research-oriented and may require GPU memory depending on the model size and training setup.
- If you want to reuse the training workflow, it is recommended to save model checkpoints and outputs in a dedicated directory.

## Recommended Next Steps

- Add a requirements.txt file for easier dependency management.
- Add a .gitignore file for notebooks, model checkpoints, and large data files.
- Refactor the notebook code into reusable Python scripts.
- Document the exact training commands and evaluation pipeline.

## License

No explicit license is included in this repository. Please check with the project owner or institution before reusing the code commercially.
