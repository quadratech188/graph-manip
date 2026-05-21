# 그래프 조작 탐지기

그래프 이미지를 업로드하면 OpenAI 비전 모델이 오해를 유발하는 시각적 조작 여부를 분석하고, Matplotlib으로 더 공정한 근사 그래프를 다시 그리는 Gradio 웹앱입니다.

## 실행

`.env` 파일을 사용할 수 있습니다:

```env
OPENAI_API_KEY=your-api-key
REQUIRE_AUTH=true
APP_PASSWORD=long-random-password
GRADIO_SERVER_NAME=127.0.0.1
GRADIO_SERVER_PORT=8050
```

```bash
uv --cache-dir .uv-cache sync
uv --cache-dir .uv-cache run python app.py
```

기본 주소:

```text
http://127.0.0.1:8050
```

## 공개 배포용 설정

기본값은 비밀번호 인증이 필요합니다. 공개 주소로 열 때도 `REQUIRE_AUTH=false`를 명시하면 누구나 업로드할 수 있게 만들 수 있습니다.

비밀번호가 필요한 공개 실행:

```bash
export OPENAI_API_KEY="your-api-key"
export REQUIRE_AUTH="true"
export APP_PASSWORD="long-random-password"
export GRADIO_SERVER_NAME="0.0.0.0"
export GRADIO_SERVER_PORT="8050"
uv --cache-dir .uv-cache run python app.py
```

`.env`에 값을 넣으면 셸에 `export`하지 않아도 앱 실행 시에만 로드됩니다.

비밀번호 없이 공개 실행:

```bash
export OPENAI_API_KEY="your-api-key"
export REQUIRE_AUTH="false"
export GRADIO_SERVER_NAME="0.0.0.0"
export GRADIO_SERVER_PORT="8050"
uv --cache-dir .uv-cache run python app.py
```

코드에 포함된 보호 장치:

- `REQUIRE_AUTH=true`이면 `APP_PASSWORD`가 없을 때 실행이 중단됩니다.
- 인증을 켠 경우 `APP_PASSWORD`는 최소 12자 이상이어야 합니다.
- 로그인 화면에는 사용자명 없이 비밀번호만 표시됩니다.
- 업로드 이미지는 서버에서 RGB PNG로 재인코딩되어 메타데이터가 제거됩니다.
- 너무 작은 이미지, 너무 큰 이미지, 과도하게 큰 재인코딩 결과는 거부됩니다.
- 클라이언트별 요청 횟수가 제한됩니다.
- Gradio queue 크기와 동시 실행 수가 제한됩니다.
- OpenAI API 키는 서버 환경 변수로만 사용됩니다.
- `share=False`가 고정되어 Gradio 임시 공개 링크가 자동 생성되지 않습니다.
- `REQUIRE_AUTH=false`이면 공개 업로드를 허용하지만, 요청 제한은 계속 적용됩니다.

참고: 이 비밀번호 화면은 앱 내부 접근 제어입니다. 실제 공개 운영에서는 HTTPS 프록시, 방화벽, Cloudflare Access 같은 외부 접근 제어를 함께 쓰는 편이 더 강합니다.

## 화면 출력

- 분석 결과와 모델 설명은 한국어로 출력됩니다.
- 상단에는 “그래프 왜곡 위험도”가 0-100% 막대로 표시됩니다.
- 막대는 초록(공정)에서 빨강(심각)으로 이어지며, 점수가 높을수록 시각적 왜곡이나 오해 유발 가능성이 큽니다.
- 수정 그래프는 한국어 폰트가 깨지지 않도록 시스템의 `NanumGothic`, `Noto Sans CJK KR`, `Noto Sans KR` 등을 자동으로 사용합니다.

## 모델 설정

```bash
export OPENAI_MODEL="gpt-5.5"
```

기본값은 `gpt-5.5`입니다. 공식 OpenAI 모델 문서 기준으로 `gpt-5.5`는 복잡한 추론 작업에 권장되는 플래그십 모델이고, 비용/속도가 더 중요하면 `gpt-5.4-mini` 또는 `gpt-5.4-nano`를 고려할 수 있습니다.

## 참고

- 수정 그래프는 이미지에서 보이는 값을 기반으로 재구성하므로 근사값입니다.
- 최종 발표나 출판에는 원본 데이터를 사용하세요.
- 이 앱은 시각적 조작 가능성을 판단하지만, 이미지만으로 조작 의도까지 증명할 수는 없습니다.
