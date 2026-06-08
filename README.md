# Prompt Forge

A local command-line prompt engineering toolkit powered by Ollama.

`prompt_forge.py` helps you generate, improve, and refine LLM prompts by:
- creating production-ready system prompts from an app description,
- improving existing prompts based on requested changes,
- suggesting concrete refinements,
- saving prompts to a file.

## Prerequisites

- Python 3.9+
- Ollama installed and running
- A pulled Ollama model such as `llama3`

## Install dependencies

```bash
pip install --upgrade pip
pip install requests
```

## Setup

1. Pull a model:
   ```bash
   ollama pull llama3
   ```
2. Start Ollama in a separate terminal:
   ```bash
   ollama serve
   ```

## Usage

From the `Qualcomm/Prompt_Forge/app` folder:

### Run the tool
```bash
python prompt_forge.py
```

### Optional arguments
```bash
python prompt_forge.py --model mistral
python prompt_forge.py --host http://localhost:11434
```

## Features

- **Generate a new prompt** from a description of your application or use case.
- **Improve an existing prompt** using user-specified change requests.
- **Iteratively refine** prompts until they meet your needs.
- **Save prompts** to a local file.
- **Ollama health check** verifies the server and model before generating.

## Recommended workflow

1. Choose option `1` to generate a fresh prompt from a use case description.
2. Review the prompt inside the generated prompt box.
3. Accept suggestions or choose option `2` to improve an existing prompt.
4. Repeat refinements with the built-in loop until you are happy with the result.

## Troubleshooting

- If the script cannot connect to Ollama, ensure `ollama serve` is running.
- If the selected model is unavailable, pull it with:
  ```bash
  ollama pull <model>
  ```
- If the script exits with an Ollama connection error, verify the `--host` URL matches your local server.

## Notes

This tool uses Ollama's local API to generate and refine prompts entirely on your machine without sending data to the cloud.
