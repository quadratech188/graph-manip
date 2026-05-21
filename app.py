import base64
import io
import json
import os
import re
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".matplotlib"))

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from openai import OpenAI
from PIL import Image


MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1")

SYSTEM_PROMPT = """You are a forensic data-visualization reviewer.
Analyze the uploaded graph image for misleading or malicious modification.
Look for truncated axes, nonzero baselines on bar charts, distorted aspect ratios,
inconsistent scales, cherry-picked ranges, missing context, ambiguous labels,
inverted axes, area/volume exaggeration, hidden uncertainty, and visual edits.

Return ONLY valid JSON matching this shape:
{
  "verdict": "likely_malicious" | "possibly_misleading" | "likely_fair" | "unclear",
  "confidence": 0.0,
  "summary": "short plain-language result",
  "issues": [
    {
      "type": "issue name",
      "severity": "low" | "medium" | "high",
      "evidence": "what visible feature supports this",
      "why_misleading": "why this can change interpretation"
    }
  ],
  "chart": {
    "type": "bar" | "line" | "scatter" | "unknown",
    "title": "best inferred title or empty string",
    "x_label": "best inferred x-axis label or empty string",
    "y_label": "best inferred y-axis label or empty string",
    "series": [
      {
        "name": "series name",
        "points": [{"x": "category or x value", "y": 12.3}]
      }
    ]
  },
  "fixes": ["specific correction to make the graph fairer"],
  "limitations": ["uncertainty caused by image-only analysis"]
}

If exact data cannot be read, estimate visible values conservatively and say they
are approximate in limitations. Do not invent a source dataset."""


def encode_image(image: Image.Image) -> str:
    image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def extract_json(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("The model did not return JSON.")
        return json.loads(match.group(0))


def call_openai(image: Image.Image) -> dict[str, Any]:
    if not os.getenv("OPENAI_API_KEY"):
        raise gr.Error("OPENAI_API_KEY is not set. Add it to your environment and restart the app.")

    client = OpenAI()
    response = client.responses.create(
        model=MODEL,
        instructions=SYSTEM_PROMPT,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Inspect this graph image. Decide whether it appears "
                            "maliciously modified or misleading, then extract enough "
                            "approximate data to redraw a fairer version."
                        ),
                    },
                    {"type": "input_image", "image_url": encode_image(image)},
                ],
            }
        ],
    )
    return extract_json(response.output_text)


def coerce_points(series: list[dict[str, Any]]) -> list[tuple[str, list[str], list[float]]]:
    coerced = []
    for index, item in enumerate(series or []):
        name = str(item.get("name") or f"Series {index + 1}")
        x_values = []
        y_values = []
        for point in item.get("points") or []:
            try:
                y = float(point.get("y"))
            except (TypeError, ValueError):
                continue
            x_values.append(str(point.get("x", len(x_values) + 1)))
            y_values.append(y)
        if x_values and y_values:
            coerced.append((name, x_values, y_values))
    return coerced


def make_text_image(title: str, lines: list[str]) -> Image.Image:
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.axis("off")
    ax.text(0.03, 0.94, title, fontsize=18, fontweight="bold", va="top")
    wrapped = "\n".join(lines[:12])
    ax.text(0.03, 0.84, wrapped, fontsize=11, va="top", linespacing=1.45)
    return figure_to_image(fig)


def figure_to_image(fig: plt.Figure) -> Image.Image:
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def redraw_chart(analysis: dict[str, Any]) -> Image.Image:
    chart = analysis.get("chart") or {}
    data = coerce_points(chart.get("series") or [])
    if not data:
        lines = [
            "A fixed graph could not be redrawn because the visible data was not readable enough.",
            "",
            "Recommended fix checklist:",
            *[f"- {fix}" for fix in analysis.get("fixes", [])],
            "",
            "Use the original source data when possible; image-only reconstruction is approximate.",
        ]
        return make_text_image("Fixed version needs source data", lines)

    chart_type = str(chart.get("type") or "unknown").lower()
    title = chart.get("title") or "Corrected chart from approximate extracted data"
    x_label = chart.get("x_label") or ""
    y_label = chart.get("y_label") or ""

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]

    if chart_type == "bar":
        labels = data[0][1]
        positions = np.arange(len(labels))
        width = min(0.8 / max(len(data), 1), 0.34)
        for index, (name, _, y_values) in enumerate(data):
            offset = (index - (len(data) - 1) / 2) * width
            ax.bar(
                positions + offset,
                y_values[: len(labels)],
                width=width,
                label=name,
                color=colors[index % len(colors)],
            )
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ymin = min(min(values) for _, _, values in data)
        ymax = max(max(values) for _, _, values in data)
        if ymin >= 0:
            ax.set_ylim(bottom=0, top=ymax * 1.12 if ymax else 1)
        else:
            padding = (ymax - ymin) * 0.12 or 1
            ax.set_ylim(ymin - padding, ymax + padding)
    elif chart_type == "scatter":
        for index, (name, x_values, y_values) in enumerate(data):
            x_numeric = numeric_or_positions(x_values)
            ax.scatter(x_numeric, y_values, label=name, s=55, color=colors[index % len(colors)])
        apply_x_labels(ax, data[0][1])
    else:
        for index, (name, x_values, y_values) in enumerate(data):
            x_numeric = numeric_or_positions(x_values)
            ax.plot(
                x_numeric,
                y_values,
                marker="o",
                linewidth=2.2,
                label=name,
                color=colors[index % len(colors)],
            )
        apply_x_labels(ax, data[0][1])

    ax.set_title(f"{title}\nCorrected view based on approximate image extraction", pad=14)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if len(data) > 1 or data[0][0].lower() not in {"series 1", "value", ""}:
        ax.legend(frameon=False)

    fig.text(
        0.01,
        0.01,
        "Note: values are reconstructed from the image; use source data for publication.",
        fontsize=8,
        color="#525252",
    )
    return figure_to_image(fig)


def numeric_or_positions(values: list[str]) -> list[float]:
    numeric = []
    for value in values:
        try:
            numeric.append(float(value))
        except ValueError:
            return list(range(len(values)))
    return numeric


def apply_x_labels(ax: plt.Axes, labels: list[str]) -> None:
    if not labels:
        return
    try:
        [float(label) for label in labels]
    except ValueError:
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right")


def format_report(analysis: dict[str, Any]) -> str:
    verdict = str(analysis.get("verdict", "unclear")).replace("_", " ").title()
    confidence = analysis.get("confidence", 0)
    summary = analysis.get("summary", "No summary returned.")
    issues = analysis.get("issues") or []
    fixes = analysis.get("fixes") or []
    limitations = analysis.get("limitations") or []

    lines = [
        f"## {verdict}",
        f"Confidence: {confidence}",
        "",
        summary,
        "",
        "### Evidence",
    ]
    if issues:
        for issue in issues:
            lines.append(
                f"- **{issue.get('severity', 'unknown').title()} - {issue.get('type', 'Issue')}**: "
                f"{issue.get('evidence', '')} {issue.get('why_misleading', '')}".strip()
            )
    else:
        lines.append("- No specific manipulation was identified from the image.")

    lines.extend(["", "### Suggested Fixes"])
    lines.extend([f"- {fix}" for fix in fixes] or ["- No fixes returned."])

    lines.extend(["", "### Limitations"])
    lines.extend([f"- {item}" for item in limitations] or ["- Image-only analysis cannot prove intent."])
    return "\n".join(lines)


def analyze_graph(image: Image.Image | None) -> tuple[str, Image.Image, str]:
    if image is None:
        raise gr.Error("Upload a graph image first.")

    analysis = call_openai(image)
    fixed_image = redraw_chart(analysis)
    raw_json = json.dumps(analysis, indent=2, ensure_ascii=False)
    return format_report(analysis), fixed_image, raw_json


with gr.Blocks(title="Graph Manipulation Inspector") as demo:
    gr.Markdown(
        "# Graph Manipulation Inspector\n"
        "Upload a graph image. The app checks for misleading visual edits and redraws a fairer approximate version."
    )
    with gr.Row():
        image_input = gr.Image(type="pil", label="Graph image")
        with gr.Column():
            report_output = gr.Markdown(label="Analysis")
            fixed_output = gr.Image(type="pil", label="Fixed graph")
    raw_output = gr.Code(label="Raw model JSON", language="json")
    analyze_button = gr.Button("Analyze graph", variant="primary")
    analyze_button.click(
        analyze_graph,
        inputs=image_input,
        outputs=[report_output, fixed_output, raw_output],
    )


if __name__ == "__main__":
    port = int(os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT") or "8050")
    demo.launch(theme=gr.themes.Soft(), server_port=port)
