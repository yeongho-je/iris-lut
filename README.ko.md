<p align="center">
  <img src="./web/public/favicon.svg" width="84" height="84" alt="IRIS 로고" />
</p>

<h1 align="center">IRIS — AI Color Grading</h1>

<p align="center">
  <strong>신경망 16/32-bit HDR 3D LUT 엔진 · 무서버 WebGL2 스튜디오</strong><br />
  <a href="./README.md">English Documentation</a> ·
  <a href="https://yeongho-je.github.io/iris-lut/">라이브 데모</a> ·
  <a href="./MODEL_CARD.md">모델 카드</a>
</p>

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-0284c7" />
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776ab" />
  <img alt="WebGL2" src="https://img.shields.io/badge/WebGL2-6--Tetrahedral-38bdf8" />
  <img alt="Client-Side" src="https://img.shields.io/badge/inference-100%25%20local%20FP16-34d399" />
</p>

<p align="center">
  <a href="https://yeongho-je.github.io/iris-lut/">
    <img src="./docs/assets/showcase_banner.webp" alt="IRIS AI Color Grading — 신경망 3D LUT 슬라이드 비교" width="100%" />
  </a>
</p>

---

## 개요

**IRIS**는 AI 컬러그레이딩을 **해상도 독립적인 3D LUT 합성 문제**로 설계한 오픈소스 엔진입니다.
HDR 노출 변화에서 쉽게 깨지는 픽셀 단위 변환 모델 대신, 경량 **Fusion v2** 신경망이 **ACEScct 스타일 C¹ 선형-토 로그 셰이퍼** 공간에서 원본과 레퍼런스 이미지를 분석해 하나의 카메라 독립적 3D 컬러 룩업 테이블을 예측합니다.

LUT는 **엄격히 단조로운 33-노트 1D 누적 스플라인**, **3×3 컬러 행렬**, **버킷 균등 48-SVD 직교 잔차 기저** 및 단조 투영(`SiLU + LayerNorm + 잔차 스킵`, 활성 채널 100%)과 **존별 Oklab 틴트 통계**로 합성되어 단조성 위반 `0.00%`와 **TPDF 디더링**이 적용된 원본 1:1 해상도 **WebGL2 6-사면체** 실시간 렌더링을 제공합니다.

> **웹 라이브 스튜디오**: [https://yeongho-je.github.io/iris-lut/](https://yeongho-je.github.io/iris-lut/)  
> 모든 AI 추론은 방문자의 브라우저에서 **100% 로컬 FP16**으로 실행되며, 어떤 이미지도 외부 서버로 전송되지 않습니다.

---

## 아키텍처

<p align="center">
  <img src="./docs/assets/architecture.svg" alt="IRIS 3D LUT 합성 아키텍처" width="100%" />
</p>

1. **C¹ 선형-토 로그 셰이퍼 & 240차원 통계** — 무제한 HDR 선형 RGB를 셰이퍼 공간으로 매핑하고 `64×64×4` 프록시와 Oklab·히스토그램·존별 틴트 통계를 추출합니다.
2. **융합 v2 인코더** — 원본과 레퍼런스를 공유 Conv 스템과 공간 가중 풀링으로 인코딩한 뒤 `[z_s, z_r, z_r − z_s, z_s ⊙ z_r]`를 `SiLU + LayerNorm + 잔차 스킵`으로 융합합니다(활성 채널 100%).
3. **스플라인 + 행렬 + SVD 합성 헤드** — 단조 33-노트 1D 스플라인, 잔차 3×3 행렬, 버킷 균등 48개 SVD 가중치를 출력합니다.
4. **6-사면체 런타임 & 정밀 `.cube` 출력** — WebGL2(`RGBA32F` 3D 텍스처 + TPDF IGN 디더링)에서 즉시 셰이딩하며, 단조 투영된 `17³` / `33³` / `65³` 격자의 `.cube` 파일을 생성합니다.

---

## 실측 벤치마크

| 모델 | 도메인 | 셰이퍼 EV 범위 | 보정 전 ΔE | 홀드아웃 ΔE | 단조성 위반 | ONNX CPU |
|---|---|---:|---:|---:|---:|---:|
| **`iris-cinema-base`** | 실사 / 시네마 | `-12.0 ~ +4.0 EV` | 8.43 | **3.94** | 0.00% | `1.05 ms` |
| **`iris-illust-base`** | 일러스트 | `-10.0 ~ +2.0 EV` | 7.54 | **3.64** | 0.00% | `1.16 ms` |

*도메인별 분리된 **800개 미학습 평가 장면**과 버킷 균등 층화 샘플러에서 측정한 지각 색차(Oklab `ΔE × 100`, 낮을수록 우수), 전달 `33³` 격자 단조성 검증, ONNX Runtime CPU 추론 시간입니다(브라우저 WebGL2 6-사면체 렌더링 `< 1 ms`).*

---

## Python SDK & CLI 빠른 시작

```bash
pip install git+https://github.com/yeongho-je/iris-lut.git

# 노출 EV 범위 및 Oklab 색 균형 진단
iris analyze scene.png

# 33^3 .cube 파일 추출 (GitHub Releases FP16 가중치 사용)
iris bake --source scene.png --ref target_still.jpg \
  --weights iris-cinema-base.fp16.npz --domain cinema --size 33 --bit-depth 16i

# 무의존성 ONNX opset-17 그래프 추출
iris export-onnx --weights iris-cinema-base.fp16.npz --out iris-cinema-base.onnx
```

추출된 `.cube` 파일(`17³` / `33³` / `65³`)은 **DaVinci Resolve**, **Adobe Premiere Pro**, **Blender**, **Unreal Engine 5**에서 바로 사용할 수 있습니다.

---

## 저장소 구조

```text
iris-lut/
├── docs/assets/          # 쇼케이스 배너 및 아키텍처 다이어그램
├── src/iris_lut/         # 순수 Python/NumPy SDK & CLI (셰이퍼, 6-사면체 LUT, ONNX 추출기)
├── web/                  # 인터랙티브 논문 + 플로팅 글래스 HUD WebGL2 스튜디오 (React + TS)
│   └── public/
│       ├── examples/     # 중립 샘플 4종 + 독립 레퍼런스 스틸 4종
│       ├── models/       # FP16 바이너리 가중치 (iris-cinema-base, iris-illust-base)
│       └── presets/      # 사전 계산된 FP16 신경망 쇼케이스 LUT 캐시
├── scripts/              # 쇼케이스 및 모델 패킹 스크립트
├── examples/             # Python SDK 빠른 시작 예제
├── tests/                # 수치 정합성 및 .cube 내보내기 단위 테스트
├── MODEL_CARD.md         # 상세 모델 명세 및 한계점
└── LICENSE               # MIT 라이선스 (Copyright © 2026 Yeongho Je)
```

---

## 제작자

**제영호 (Yeongho Je)** — 3D 제너럴리스트  
GitHub: [@yeongho-je](https://github.com/yeongho-je)
