# CodeEvolve configs

This folder contains configs for CodeEvolve. The `templates/` subfolder contains default templates for different backbone models, including the mock configuration for debugging CodeEvolve's evolutionary loop and subscription-backed CLI templates:

- `templates/config_codex_cli.yaml`: uses your local Codex CLI (`codex login`) ChatGPT subscription via `codex app-server` — no `API_KEY` or `API_BASE` required.
- `templates/config_gemini_cli.yaml`: uses your local Gemini CLI Google account OAuth session in headless read-only mode — no `API_KEY` or `API_BASE` required.
