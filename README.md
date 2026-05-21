# Graph Manipulation Inspector

A Gradio website that accepts an image of a graph, asks an OpenAI vision model to detect misleading or malicious visual manipulation, and redraws a fairer approximate version with Matplotlib.

## Setup

```bash
uv --cache-dir .uv-cache sync
export OPENAI_API_KEY="your-api-key"
uv --cache-dir .uv-cache run python app.py
```

Optional model override:

```bash
export OPENAI_MODEL="gpt-4.1"
```

## Notes

- The fixed graph is reconstructed from visible image data, so it is approximate.
- Use the original source dataset for any final or published correction.
- The detector can identify misleading visual patterns, but it cannot prove intent from an image alone.
