import base64
import hashlib
import io
import json
import os
import re
import time
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".matplotlib"))

import gradio as gr
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from openai import OpenAI
from PIL import Image
from dotenv import load_dotenv


load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "16000000"))
MAX_IMAGE_SIDE = int(os.getenv("MAX_IMAGE_SIDE", "6000"))
MAX_ENCODED_IMAGE_BYTES = int(os.getenv("MAX_ENCODED_IMAGE_BYTES", str(8 * 1024 * 1024)))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "3600"))
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "20"))
REQUEST_LOG: dict[str, list[float]] = {}


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def password_is_required() -> bool:
    return env_bool("REQUIRE_AUTH", True)


def validate_password_config() -> None:
    if not password_is_required():
        return
    password = (os.getenv("APP_PASSWORD") or "").strip()
    if not password:
        raise RuntimeError("REQUIRE_AUTH=true이면 APP_PASSWORD를 export로 설정해야 합니다. 예: export APP_PASSWORD='temppassword'")
    if len(password) < 12:
        raise RuntimeError("APP_PASSWORD는 최소 12자 이상으로 설정하세요.")


def authenticate(password: str) -> tuple[gr.update, gr.update, str]:
    expected = (os.getenv("APP_PASSWORD") or "").strip()
    submitted = (password or "").strip()
    if not password_is_required():
        return gr.update(visible=False), gr.update(visible=True), ""
    if not expected:
        return gr.update(visible=True), gr.update(visible=False), "서버 비밀번호가 설정되어 있지 않습니다."
    if submitted == expected:
        return gr.update(visible=False), gr.update(visible=True), ""
    return gr.update(visible=True), gr.update(visible=False), "비밀번호가 올바르지 않습니다."

SYSTEM_PROMPT = """You are a forensic data-visualization reviewer.
Analyze the uploaded graph image for misleading or malicious modification.
Look for truncated axes, nonzero baselines on bar charts, distorted aspect ratios,
inconsistent scales, cherry-picked ranges, missing context, ambiguous labels,
inverted axes, area/volume exaggeration, hidden uncertainty, and visual edits.

Write all user-facing strings in Korean.
Return ONLY valid JSON matching this shape:
{
  "verdict": "likely_malicious" | "possibly_misleading" | "likely_fair" | "unclear",
  "confidence": 0.0,
  "confidence_reason": "short Korean explanation of why this confidence level was chosen",
  "distortion_score": 0.0,
  "distortion_reason": "short Korean explanation of how visually distorted or misleading the graph appears",
  "summary": "short Korean plain-language result",
  "issues": [
    {
      "type": "Korean issue name",
      "severity": "low" | "medium" | "high",
      "evidence": "Korean description of what visible feature supports this",
      "why_misleading": "Korean explanation of why this can change interpretation"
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
  "fixes": ["Korean specific correction to make the graph fairer"],
  "limitations": ["Korean uncertainty caused by image-only analysis"]
}

If exact data cannot be read, estimate visible values conservatively and say they
are approximate in limitations. Do not invent a source dataset.

distortion_score means how misleading the visible graph design appears:
0.0 means no meaningful visual distortion found, 0.5 means moderate risk of
misleading interpretation, and 1.0 means severe visual distortion or likely
malicious manipulation."""


def configure_matplotlib_font() -> None:
    preferred_fonts = [
        "NanumGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
        "Malgun Gothic",
        "AppleGothic",
        "DejaVu Sans",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for font in preferred_fonts:
        if font in available:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False


configure_matplotlib_font()


def encode_image(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    if buffer.tell() > MAX_ENCODED_IMAGE_BYTES:
        raise gr.Error("이미지 파일이 너무 큽니다. 더 작은 이미지로 다시 업로드하세요.")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def client_key(request: gr.Request | None) -> str:
    if request is None:
        return "local"
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) or "unknown"
    forwarded = ""
    headers = getattr(request, "headers", None)
    if headers:
        forwarded = headers.get("x-forwarded-for", "").split(",")[0].strip()
    identity = forwarded or host
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def enforce_rate_limit(request: gr.Request | None) -> None:
    key = client_key(request)
    now = time.time()
    recent = [stamp for stamp in REQUEST_LOG.get(key, []) if now - stamp < RATE_LIMIT_WINDOW_SECONDS]
    if len(recent) >= RATE_LIMIT_MAX_REQUESTS:
        raise gr.Error("요청이 너무 많습니다. 잠시 후 다시 시도하세요.")
    recent.append(now)
    REQUEST_LOG[key] = recent


def validate_and_clean_image(image: Image.Image) -> Image.Image:
    if not isinstance(image, Image.Image):
        raise gr.Error("유효한 이미지 파일을 업로드하세요.")

    width, height = image.size
    if width < 64 or height < 64:
        raise gr.Error("이미지가 너무 작습니다. 그래프가 보이는 이미지를 업로드하세요.")
    if width * height > MAX_IMAGE_PIXELS or max(width, height) > MAX_IMAGE_SIDE:
        raise gr.Error("이미지 해상도가 너무 큽니다. 더 작은 이미지로 다시 업로드하세요.")

    image = image.convert("RGB")
    cleaned = Image.new("RGB", image.size, "white")
    cleaned.paste(image)
    return cleaned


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
        raise gr.Error("서버에 OPENAI_API_KEY가 설정되어 있지 않습니다.")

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
                            "이 그래프 이미지를 분석하세요. 악의적으로 조작되었거나 "
                            "오해를 유발하는지 판단하고, 더 공정한 그래프로 다시 그릴 수 "
                            "있을 만큼의 대략적인 데이터를 추출하세요. 최종 설명은 모두 한국어로 작성하세요."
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
            "이미지에서 수치를 충분히 읽을 수 없어 수정 그래프를 다시 그릴 수 없습니다.",
            "",
            "권장 수정 사항:",
            *[f"- {fix}" for fix in analysis.get("fixes", [])],
            "",
            "가능하면 원본 데이터를 사용하세요. 이미지 기반 복원은 근사값입니다.",
        ]
        return make_text_image("원본 데이터가 필요합니다", lines)

    chart_type = str(chart.get("type") or "unknown").lower()
    title = chart.get("title") or "이미지에서 추정한 데이터 기반 수정 그래프"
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

    ax.set_title(f"{title}\n이미지에서 추정한 값으로 다시 그린 공정화 버전", pad=14)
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
        "주의: 값은 이미지에서 추정한 것입니다. 발표/출판에는 원본 데이터를 사용하세요.",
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
    verdict_map = {
        "likely_malicious": "악의적 조작 가능성 높음",
        "possibly_misleading": "오해 유발 가능성 있음",
        "likely_fair": "대체로 공정해 보임",
        "unclear": "판단 불명확",
    }
    verdict = verdict_map.get(str(analysis.get("verdict", "unclear")), "판단 불명확")
    summary = analysis.get("summary", "No summary returned.")
    issues = analysis.get("issues") or []
    fixes = analysis.get("fixes") or []
    limitations = analysis.get("limitations") or []

    lines = [
        f"## {verdict}",
        "",
        summary,
        "",
        "### 근거",
    ]
    if issues:
        for issue in issues:
            lines.append(
                f"- **{issue.get('severity', 'unknown').title()} - {issue.get('type', 'Issue')}**: "
                f"{issue.get('evidence', '')} {issue.get('why_misleading', '')}".strip()
            )
    else:
        lines.append("- 이미지에서 특정 조작 근거를 찾지 못했습니다.")

    confidence_score, confidence_label = confidence_level(analysis.get("confidence"))
    confidence_reason = analysis.get("confidence_reason") or "이미지 품질과 가독성을 기준으로 판단했습니다."
    lines.extend(
        [
            "",
            "### 판정 신뢰도",
            f"- {confidence_score} ({confidence_label}): {confidence_reason}",
        ]
    )

    lines.extend(["", "### 수정 제안"])
    lines.extend([f"- {fix}" for fix in fixes] or ["- 제안된 수정 사항이 없습니다."])

    lines.extend(["", "### 한계"])
    lines.extend([f"- {item}" for item in limitations] or ["- 이미지만으로 의도를 증명할 수는 없습니다."])
    return "\n".join(lines)


def confidence_level(score: Any) -> tuple[str, str]:
    try:
        value = float(score)
    except (TypeError, ValueError):
        value = 0.0
    value = max(0.0, min(1.0, value))
    if value >= 0.85:
        return f"{value:.2f}", "높음"
    if value >= 0.65:
        return f"{value:.2f}", "중간"
    if value >= 0.40:
        return f"{value:.2f}", "낮음"
    return f"{value:.2f}", "매우 낮음"


def normalized_score(score: Any) -> float:
    try:
        value = float(score)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, value))


def distortion_level(score: float) -> str:
    if score >= 0.8:
        return "매우 높음"
    if score >= 0.6:
        return "높음"
    if score >= 0.35:
        return "중간"
    if score >= 0.15:
        return "낮음"
    return "거의 없음"


def format_distortion_gauge(analysis: dict[str, Any]) -> str:
    score = normalized_score(analysis.get("distortion_score"))
    percent = round(score * 100)
    label = distortion_level(score)
    reason = analysis.get("distortion_reason") or "축, 눈금, 비율, 데이터 범위, 시각적 강조 정도를 종합해 산정했습니다."
    criteria = [
        "0-20: 눈에 띄는 왜곡 거의 없음",
        "21-50: 해석에 영향을 줄 수 있는 경미/중간 왜곡",
        "51-80: 결론을 바꿀 수 있는 강한 왜곡",
        "81-100: 악의적 조작이 의심될 정도의 심각한 왜곡",
    ]
    items = "".join(f"<li>{item}</li>" for item in criteria)
    marker_left = max(2, min(98, percent))
    return (
        "<div style='border:1px solid #d0d7de;border-radius:8px;padding:16px;"
        "background:#ffffff;margin:8px 0 14px 0;box-shadow:0 1px 2px rgba(0,0,0,.04)'>"
        "<div style='display:flex;align-items:baseline;justify-content:space-between;gap:12px'>"
        "<div style='font-size:15px;color:#57606a;font-weight:600'>그래프 왜곡 위험도</div>"
        f"<div style='font-size:28px;font-weight:800;line-height:1.1'>{percent}% "
        f"<span style='font-size:15px;font-weight:700;color:#57606a'>({label})</span></div>"
        "</div>"
        "<div style='position:relative;height:18px;border-radius:999px;margin:14px 0 8px 0;"
        "background:linear-gradient(90deg,#16a34a 0%,#84cc16 28%,#facc15 50%,#f97316 72%,#dc2626 100%);"
        "box-shadow:inset 0 0 0 1px rgba(0,0,0,.12)'>"
        f"<div style='position:absolute;left:calc({marker_left}% - 8px);top:-5px;width:16px;height:28px;"
        "border-radius:999px;background:#111827;border:3px solid #ffffff;"
        "box-shadow:0 1px 5px rgba(0,0,0,.35)'></div>"
        "</div>"
        "<div style='display:flex;justify-content:space-between;font-size:12px;color:#57606a;margin-bottom:10px'>"
        "<span>공정</span><span>주의</span><span>심각</span>"
        "</div>"
        f"<p style='margin:8px 0 10px 0;color:#24292f'>{reason}</p>"
        "<div style='font-weight:700;margin-bottom:4px'>점수 기준</div>"
        f"<ul style='margin:0 0 0 18px;padding:0;color:#3b434b'>{items}</ul>"
        "</div>"
    )


def analyze_graph(image: Image.Image | None, request: gr.Request) -> tuple[str, str, Image.Image]:
    if image is None:
        raise gr.Error("먼저 그래프 이미지를 업로드하세요.")

    enforce_rate_limit(request)
    cleaned_image = validate_and_clean_image(image)
    analysis = call_openai(cleaned_image)
    fixed_image = redraw_chart(analysis)
    return format_report(analysis), format_distortion_gauge(analysis), fixed_image


with gr.Blocks(title="Graph Manipulation Inspector") as demo:
    auth_required = password_is_required()
    with gr.Column(visible=auth_required) as auth_panel:
        gr.Markdown("# 그래프 조작 탐지기\n비밀번호를 입력하세요.")
        password_input = gr.Textbox(label="비밀번호", type="password")
        password_error = gr.Markdown()
        unlock_button = gr.Button("입장", variant="primary")

    with gr.Column(visible=not auth_required) as app_panel:
        gr.Markdown(
            "# 그래프 조작 탐지기\n"
            "그래프 이미지를 업로드하면 오해를 유발하는 시각적 조작 여부를 분석하고, 더 공정한 근사 그래프를 다시 그립니다."
        )
        with gr.Row():
            image_input = gr.Image(type="pil", label="그래프 이미지", sources=["upload"], image_mode="RGB")
            fixed_output = gr.Image(type="pil", label="수정 그래프")
        confidence_output = gr.HTML(label="왜곡 위험도")
        report_output = gr.Markdown(label="분석 결과")
        analyze_button = gr.Button("그래프 분석", variant="primary")

    unlock_button.click(
        authenticate,
        inputs=password_input,
        outputs=[auth_panel, app_panel, password_error],
    )
    analyze_button.click(
        analyze_graph,
        inputs=image_input,
        outputs=[report_output, confidence_output, fixed_output],
        concurrency_limit=2,
    )


if __name__ == "__main__":
    validate_password_config()
    port = int(os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT") or "8050")
    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    demo.queue(max_size=16).launch(
        theme=gr.themes.Soft(),
        server_name=server_name,
        server_port=port,
        share=False,
        show_error=False,
    )
