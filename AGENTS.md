# Repository Guidelines

## Project Structure & Module Organization

This repository contains a single Gradio application for graph-manipulation analysis.

- `app.py`: main application, UI layout, OpenAI API call, image validation, rate limiting, and graph redrawing.
- `pyproject.toml`: `uv` project metadata and dependency list.
- `requirements.txt`: dependency list for non-`uv` environments.
- `README.md`: user-facing setup and deployment notes.
- `.env`: local secrets and runtime settings; ignored by git.
- `.venv/`, `.uv-cache/`, `.matplotlib/`, `__pycache__/`: generated local artifacts; ignored by git.

There is currently no dedicated `tests/` directory. Add one when behavior becomes complex enough to need regression tests.

## Build, Test, and Development Commands

Use `uv` for dependency management.

```bash
uv --cache-dir .uv-cache sync
```

Installs dependencies into the local virtual environment and updates `uv.lock`.

```bash
uv --cache-dir .uv-cache run python app.py
```

Runs the Gradio app using `.env` configuration.

```bash
uv --cache-dir .uv-cache run python -m py_compile app.py
```

Performs a fast syntax check before committing.

```bash
uv --cache-dir .uv-cache run python -c "import app; print('ok')"
```

Checks import-time errors without starting the server.

## Coding Style & Naming Conventions

Write Python with 4-space indentation and clear function names in `snake_case`. Keep UI text in Korean unless the text is an internal developer message. Prefer small helper functions for validation, formatting, and API calls. Keep secrets out of source code; read runtime values with `os.getenv()` after `.env` loading.

## Testing Guidelines

No formal test framework is configured yet. For now, run `py_compile` and the import check after every change. If adding tests, use `pytest`, place files under `tests/`, and name them `test_*.py`. Prioritize tests for image validation, password gating, rate limiting, and score formatting.

## Commit & Pull Request Guidelines

Git history is minimal, so use short imperative commit messages such as `Add distortion gauge` or `Fix dotenv loading`. Pull requests should include a concise summary, verification commands run, screenshots for UI changes, and notes about any security or configuration impact.

## Security & Configuration Tips

Use `.env` for local configuration:

```env
OPENAI_API_KEY=...
REQUIRE_AUTH=true
APP_PASSWORD=long-random-password
```

Do not commit `.env` or API keys. `REQUIRE_AUTH=false` intentionally allows public uploads, but rate limits and image size checks still apply. For real public deployment, use HTTPS and an external access-control layer.
