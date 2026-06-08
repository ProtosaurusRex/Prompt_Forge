#!/usr/bin/env python3
"""
prompt_forge.py — Ollama-powered LLM Prompt Generator & Improver
HealthBridge AI · Local inference via Ollama

Usage:
    python prompt_forge.py
    python prompt_forge.py --model mistral
    python prompt_forge.py --host http://localhost:11434
"""

print("Warming up the Forge...")
import argparse
import json
import re
import sys
import textwrap
from typing import Optional
import urllib.request
import urllib.error

# ── Config ────────────────────────────────────────────────────────────────────

DEFAULT_HOST  = "http://localhost:11434"
DEFAULT_MODEL = "llama3"
NUM_PREDICT   = 2048

# ── ANSI colours ──────────────────────────────────────────────────────────────

class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    GREEN   = "\033[38;5;120m"   # mint
    YELLOW  = "\033[38;5;228m"   # lime-yellow
    CYAN    = "\033[38;5;117m"   # soft cyan
    PINK    = "\033[38;5;211m"   # soft pink
    MUTED   = "\033[38;5;242m"   # grey
    WHITE   = "\033[97m"
    BG_DARK = "\033[48;5;234m"

def c(text: str, colour: str) -> str:
    return f"{colour}{text}{C.RESET}"

# ── UI helpers ─────────────────────────────────────────────────────────────────

DIVIDER = c("─" * 64, C.MUTED)

def banner():
    print()
    print(c("╔══════════════════════════════════════════════════════════════╗", C.GREEN))
    print(c("║", C.GREEN) + c("  ⚡ PROMPT FORGE", C.YELLOW) + c(" · Ollama-powered prompt engineering", C.MUTED) + c("  ║", C.GREEN))
    print(c("╚══════════════════════════════════════════════════════════════╝", C.GREEN))
    print()

def section_header(title: str):
    print()
    print(DIVIDER)
    print(c(f"  {title}", C.CYAN + C.BOLD))
    print(DIVIDER)
    print()

def label(text: str) -> str:
    return c(f"  ▸ {text}", C.YELLOW)

def info(text: str):
    print(c(f"  ℹ  {text}", C.MUTED))

def success(text: str):
    print(c(f"  ✓  {text}", C.GREEN))

def warn(text: str):
    print(c(f"  ⚠  {text}", C.PINK))

def prompt_box(text: str):
    """Render the generated prompt inside a bordered box."""
    print()
    print(c("  ┌─ Generated Prompt " + "─" * 43, C.GREEN))
    for line in text.strip().splitlines():
        wrapped = textwrap.wrap(line, width=74) or [""]
        for wl in wrapped:
            print(c("  │ ", C.GREEN) + c(wl, C.WHITE))
    print(c("  └" + "─" * 62, C.GREEN))
    print()

def suggestions_box(suggestions: list[str]):
    """Render refinement suggestions as a numbered list."""
    print()
    print(c("  ┌─ Refinement Suggestions " + "─" * 37, C.YELLOW))
    for i, s in enumerate(suggestions, 1):
        wrapped = textwrap.wrap(s, width=70)
        for j, wl in enumerate(wrapped):
            prefix = c(f"  │  {i}. ", C.YELLOW) if j == 0 else c("  │     ", C.YELLOW)
            print(prefix + c(wl, C.MUTED))
    print(c("  └" + "─" * 62, C.YELLOW))
    print()

def ask(prompt_text: str, valid: Optional[list[str]] = None) -> str:
    """Read user input, optionally validating against a list."""
    while True:
        sys.stdout.write(label(prompt_text) + " ")
        sys.stdout.flush()
        value = input().strip()
        if not value:
            warn("Please enter a value.")
            continue
        if valid:
            if value.lower() in [v.lower() for v in valid]:
                return value.lower()
            warn(f"Please enter one of: {', '.join(valid)}")
        else:
            return value

def ask_multiline(prompt_text: str) -> str:
    """
    Read a multi-line paste from the user.
    User types END on its own line to finish.
    """
    print(label(prompt_text))
    info("Paste your prompt below, then type  END  on its own line and press Enter.")
    lines = []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()

# ── Ollama API ─────────────────────────────────────────────────────────────────

def ollama_generate(host: str, model: str, prompt_text: str) -> str:
    """Call Ollama /api/generate (non-streaming) and return the response string."""
    payload = json.dumps({
        "model": model,
        "prompt": prompt_text,
        "stream": False,
        "options": {"num_predict": NUM_PREDICT}
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{host}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "").strip()
    except urllib.error.URLError as e:
        raise ConnectionError(
            f"Cannot reach Ollama at {host}. "
            "Is the server running? Try: ollama serve"
        ) from e

def check_ollama(host: str, model: str):
    """Verify Ollama is reachable and the model is available."""
    try:
        req = urllib.request.Request(f"{host}/api/tags")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m["name"].split(":")[0] for m in data.get("models", [])]
        if model not in models:
            warn(f"Model '{model}' not found locally. Pulling may take a moment.")
            info(f"Available: {', '.join(models) or 'none'}")
            info(f"Run:  ollama pull {model}")
            sys.exit(1)
        success(f"Connected to Ollama · model: {c(model, C.GREEN)}")
    except Exception as e:
        warn(f"Ollama check failed: {e}")
        sys.exit(1)

# ── Prompt builders ────────────────────────────────────────────────────────────

GENERATE_SYSTEM = """You are an expert LLM prompt engineer. Your job is to write a high-quality, production-ready system prompt for the application described by the user.

Rules:
- Write only the prompt itself — no preamble, no markdown fences, no explanation.
- The prompt should be clear, specific, and include concrete instructions.
- Include role, task, constraints, output format, and tone where relevant.
- If the use case involves structured output (JSON, lists, etc.), specify the schema.
- Aim for 150–400 words unless the use case demands more."""

IMPROVE_SYSTEM = """You are an expert LLM prompt engineer specialising in prompt critique and revision.

Rules:
- Rewrite the prompt to be clearer, more specific, and more effective.
- Apply changes the user has requested; do not ignore them.
- Write only the improved prompt itself — no preamble, no markdown fences, no explanation.
- Preserve the original intent while fixing weaknesses.
- If the original prompt is missing role, constraints, or output format — add them."""

SUGGEST_SYSTEM = """You are an expert LLM prompt engineer. The user has just generated or improved a prompt for a specific application. Your job is to suggest exactly 5 concrete, actionable ways to further refine or improve it.

Rules:
- Be specific — reference what is actually in the prompt.
- Each suggestion must be a single sentence starting with an imperative verb (e.g. Add, Replace, Specify, Include, Remove).
- Output ONLY a JSON array of 5 strings, no other text, no markdown fences.
- Example format: ["Add a constraint...", "Specify the output schema...", ...]"""


def build_generate_prompt(app_description: str) -> str:
    return (
        f"{GENERATE_SYSTEM}\n\n"
        f"Application description:\n{app_description}\n\n"
        f"Write the system prompt now:"
    )

def build_improve_prompt(original: str, changes: str) -> str:
    return (
        f"{IMPROVE_SYSTEM}\n\n"
        f"Original prompt:\n{original}\n\n"
        f"Requested changes:\n{changes}\n\n"
        f"Write the improved prompt now:"
    )

def build_suggest_prompt(generated_prompt: str, use_case: str) -> str:
    return (
        f"{SUGGEST_SYSTEM}\n\n"
        f"Use case context: {use_case}\n\n"
        f"Prompt:\n{generated_prompt}\n\n"
        f"Output the JSON array:"
    )

# ── Suggestion parser ──────────────────────────────────────────────────────────

def parse_suggestions(raw: str) -> list[str]:
    """Extract a list of strings from a JSON array response, with fallback."""
    # Strip any stray markdown fences
    cleaned = re.sub(r"```[a-z]*", "", raw).strip().strip("`").strip()
    # Try to find JSON array
    match = re.search(r"\[.*?\]", cleaned, re.DOTALL)
    if match:
        try:
            suggestions = json.loads(match.group(0))
            if isinstance(suggestions, list):
                return [str(s) for s in suggestions[:6]]
        except json.JSONDecodeError:
            pass
    # Fallback: split numbered lines
    lines = [l.strip() for l in cleaned.splitlines() if l.strip()]
    suggestions = []
    for line in lines:
        line = re.sub(r"^[\d]+[\.\)]\s*", "", line)
        if line:
            suggestions.append(line)
    return suggestions[:6] if suggestions else ["(Could not parse suggestions — try a different model or check Ollama output.)"]

# ── Spinner ────────────────────────────────────────────────────────────────────

import threading
import time

class Spinner:
    FRAMES = ["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"]

    def __init__(self, message: str):
        self.message = message
        self._stop  = threading.Event()
        self._thread = threading.Thread(target=self._spin, daemon=True)

    def _spin(self):
        i = 0
        while not self._stop.is_set():
            frame = self.FRAMES[i % len(self.FRAMES)]
            sys.stdout.write(f"\r  {c(frame, C.GREEN)}  {c(self.message, C.MUTED)}  ")
            sys.stdout.flush()
            time.sleep(0.1)
            i += 1

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        sys.stdout.write("\r" + " " * 70 + "\r")
        sys.stdout.flush()

# ── Save helper ────────────────────────────────────────────────────────────────

def offer_save(prompt_text: str):
    print()
    sys.stdout.write(label("Save this prompt to a file? (y/n): "))
    sys.stdout.flush()
    choice = input().strip().lower()
    if choice == "y":
        sys.stdout.write(label("Filename (e.g. my_prompt.txt): "))
        sys.stdout.flush()
        fname = input().strip()
        if not fname:
            fname = "generated_prompt.txt"
        with open(fname, "w", encoding="utf-8") as f:
            f.write(prompt_text)
        success(f"Saved to {c(fname, C.GREEN)}")

# ── Main flow ──────────────────────────────────────────────────────────────────

def flow_generate(host: str, model: str):
    section_header("GENERATE — New Prompt")

    app_description = ask(
        "Describe the app or use case for this prompt.\n  "
        "(e.g. 'A customer support chatbot for a SaaS product that handles billing questions')"
    )

    with Spinner("Generating prompt…"):
        raw = ollama_generate(host, model, build_generate_prompt(app_description))

    prompt_box(raw)

    # Refinement suggestions
    use_case_summary = app_description[:200]
    with Spinner("Generating refinement suggestions…"):
        raw_suggestions = ollama_generate(host, model, build_suggest_prompt(raw, use_case_summary))

    suggestions = parse_suggestions(raw_suggestions)
    suggestions_box(suggestions)
    offer_save(raw)
    return raw, app_description


def flow_improve(host: str, model: str):
    section_header("IMPROVE — Existing Prompt")

    original_prompt = ask_multiline("Paste the prompt you want to improve:")
    changes_requested = ask(
        "What changes should be made?\n  "
        "(e.g. 'Make it stricter about output format and add a language tone constraint')"
    )

    with Spinner("Improving prompt…"):
        raw = ollama_generate(host, model, build_improve_prompt(original_prompt, changes_requested))

    prompt_box(raw)

    # Derive use-case context from the original + changes
    use_case_summary = f"Original: {original_prompt[:150]}. Changes: {changes_requested[:100]}"
    with Spinner("Generating refinement suggestions…"):
        raw_suggestions = ollama_generate(host, model, build_suggest_prompt(raw, use_case_summary))

    suggestions = parse_suggestions(raw_suggestions)
    suggestions_box(suggestions)
    offer_save(raw)
    return raw, changes_requested


def iterate_loop(host: str, model: str, current_prompt: str, context: str):
    """Ask if the user wants to keep refining in a loop."""
    while True:
        print()
        sys.stdout.write(label("Improve this prompt further? (y/n): "))
        sys.stdout.flush()
        choice = input().strip().lower()
        if choice != "y":
            break

        section_header("ITERATE — Apply More Changes")
        changes_requested = ask(
            "What additional changes do you want?\n  "
            "(e.g. 'Add few-shot examples' or 'Make the tone more concise')"
        )
        with Spinner("Improving prompt…"):
            current_prompt = ollama_generate(
                host, model,
                build_improve_prompt(current_prompt, changes_requested)
            )
        prompt_box(current_prompt)

        use_case = f"{context[:100]}. Latest change: {changes_requested[:100]}"
        with Spinner("Generating refinement suggestions…"):
            raw_suggestions = ollama_generate(
                host, model,
                build_suggest_prompt(current_prompt, use_case)
            )
        suggestions = parse_suggestions(raw_suggestions)
        suggestions_box(suggestions)
        offer_save(current_prompt)


def main():
    parser = argparse.ArgumentParser(
        description="Prompt Forge — Ollama-powered LLM prompt engineer"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--host",  default=DEFAULT_HOST,  help=f"Ollama host URL (default: {DEFAULT_HOST})")
    args = parser.parse_args()

    banner()
    info(f"Host:  {args.host}")
    info(f"Model: {args.model}")
    print()

    # Ollama health check
    check_ollama(args.host, args.model)

    # Mode selection
    section_header("WHAT WOULD YOU LIKE TO DO?")
    print(c("  [1]", C.YELLOW) + "  Generate a new prompt from scratch")
    print(c("  [2]", C.YELLOW) + "  Improve an existing prompt")
    print()
    mode = ask("Enter 1 or 2:", valid=["1", "2"])

    if mode == "1":
        prompt_result, context = flow_generate(args.host, args.model)
    else:
        prompt_result, context = flow_improve(args.host, args.model)

    # Offer iterative refinement
    iterate_loop(args.host, args.model, prompt_result, context)

    print()
    print(DIVIDER)
    success("All done! Your prompt is ready to use.")
    print(DIVIDER)
    print()

print("The Forge is hot and ready to shape your prompts. Let's get started!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
        warn("Interrupted. Goodbye.")
        sys.exit(0)
    except ConnectionError as e:
        warn(str(e))
        sys.exit(1)