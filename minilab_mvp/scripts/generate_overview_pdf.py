"""Generate a comprehensive, deep-dive Korean Master Technical Reference PDF for LabWorld (Phase 1–4)."""

from __future__ import annotations

import os
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = PROJECT_ROOT / "LabWorld_Technical_Overview.pdf"

FONT_REG = r"C:\Windows\Fonts\malgun.ttf"
FONT_BOLD = r"C:\Windows\Fonts\malgunbd.ttf"
pdfmetrics.registerFont(TTFont("Malgun", FONT_REG))
pdfmetrics.registerFont(TTFont("MalgunBold", FONT_BOLD if os.path.exists(FONT_BOLD) else FONT_REG))

NAVY = colors.HexColor("#0F1F3D")
BLUE = colors.HexColor("#1A56DB")
TEAL = colors.HexColor("#0E9F6E")
AMBER = colors.HexColor("#B45309")
PURPLE = colors.HexColor("#6C2BD9")
ROSE = colors.HexColor("#BE185D")
SLATE = colors.HexColor("#273449")
MUTED = colors.HexColor("#64748B")
BG_LIGHT = colors.HexColor("#F8FAFC")
BG_BLUE = colors.HexColor("#EFF6FF")
BG_TEAL = colors.HexColor("#ECFDF5")
BG_AMBER = colors.HexColor("#FFFBEB")
BG_PURPLE = colors.HexColor("#F5F3FF")
BORDER = colors.HexColor("#CBD5E1")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleKR", parent=base["Title"], fontName="MalgunBold", fontSize=22, leading=28, textColor=NAVY, spaceAfter=6
        ),
        "subtitle": ParagraphStyle(
            "SubKR", parent=base["Normal"], fontName="Malgun", fontSize=10.5, leading=15, textColor=MUTED, spaceAfter=12
        ),
        "h1": ParagraphStyle(
            "H1KR", parent=base["Heading1"], fontName="MalgunBold", fontSize=13.5, leading=19, textColor=NAVY, spaceBefore=10, spaceAfter=5
        ),
        "h2": ParagraphStyle(
            "H2KR", parent=base["Heading2"], fontName="MalgunBold", fontSize=10.8, leading=15, textColor=BLUE, spaceBefore=8, spaceAfter=3
        ),
        "h3": ParagraphStyle(
            "H3KR", parent=base["Heading3"], fontName="MalgunBold", fontSize=9.6, leading=13.5, textColor=TEAL, spaceBefore=5, spaceAfter=2
        ),
        "body": ParagraphStyle(
            "BodyKR", parent=base["Normal"], fontName="Malgun", fontSize=9.1, leading=14.0, textColor=SLATE, spaceAfter=4
        ),
        "bullet": ParagraphStyle(
            "BulletKR", parent=base["Normal"], fontName="Malgun", fontSize=8.9, leading=13.4, leftIndent=11, textColor=SLATE, spaceAfter=2.5
        ),
        "code": ParagraphStyle(
            "CodeKR", parent=base["Normal"], fontName="Malgun", fontSize=8.2, leading=12.0, leftIndent=8, textColor=NAVY, backColor=BG_LIGHT, spaceAfter=4
        ),
        "callout": ParagraphStyle(
            "CalloutKR", parent=base["Normal"], fontName="Malgun", fontSize=8.9, leading=13.5, textColor=NAVY
        ),
        "caption": ParagraphStyle(
            "CapKR", parent=base["Normal"], fontName="Malgun", fontSize=8.0, leading=11, textColor=MUTED, alignment=1, spaceAfter=7
        ),
        "cell": ParagraphStyle(
            "CellKR", parent=base["Normal"], fontName="Malgun", fontSize=8.0, leading=11.3, textColor=SLATE
        ),
        "cell_hdr": ParagraphStyle(
            "CellHdrKR", parent=base["Normal"], fontName="MalgunBold", fontSize=8.1, leading=11.3, textColor=colors.white
        ),
    }


def _callout_box(text: str, st: dict[str, ParagraphStyle], bg=BG_BLUE, border=BLUE) -> Table:
    tbl = Table([[Paragraph(text, st["callout"])]], colWidths=[174 * mm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.5, border),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return tbl


def _code_box(lines: list[str], st: dict[str, ParagraphStyle]) -> Table:
    html = "<br/>".join(lines)
    tbl = Table([[Paragraph(html, st["code"])]], colWidths=[174 * mm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def _styled_table(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    st: dict[str, ParagraphStyle],
) -> Table:
    data = [[Paragraph(h, st["cell_hdr"]) for h in headers]]
    for r in rows:
        data.append([Paragraph(str(c), st["cell"]) for c in r])
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    return tbl


def _architecture_diagram() -> Drawing:
    d = Drawing(174 * mm, 64 * mm)

    def box(x, y, w, h, title, sub, fill, stroke):
        d.add(Rect(x, y, w, h, rx=4, ry=4, fillColor=fill, strokeColor=stroke, strokeWidth=1.3))
        d.add(String(x + w / 2, y + h - 13, title, fontName="MalgunBold", fontSize=8.4, fillColor=NAVY, textAnchor="middle"))
        d.add(String(x + w / 2, y + h - 25, sub, fontName="Malgun", fontSize=7.0, fillColor=SLATE, textAnchor="middle"))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=NAVY, strokeWidth=1.2))
        if abs(x2 - x1) >= abs(y2 - y1):
            sgn = 1 if x2 > x1 else -1
            d.add(Polygon([x2, y2, x2 - 5 * sgn, y2 + 3, x2 - 5 * sgn, y2 - 3], fillColor=NAVY, strokeColor=NAVY))
        else:
            sgn = 1 if y2 > y1 else -1
            d.add(Polygon([x2, y2, x2 - 3, y2 - 5 * sgn, x2 + 3, y2 - 5 * sgn], fillColor=NAVY, strokeColor=NAVY))

    bw, bh = 38 * mm, 18 * mm
    y_top, y_bot = 42 * mm, 7 * mm
    box(2 * mm, y_top, bw, bh, "1. LLM 과학자", "가설 & VirtualLabTools", BG_BLUE, BLUE)
    box(46 * mm, y_top, bw, bh, "2. 가상 실험실", "World Model + CVAE 리허설", BG_TEAL, TEAL)
    box(90 * mm, y_top, bw, bh, "3. 이중 목적 선별", "최적화 + 반증 (2~4개)", BG_AMBER, AMBER)
    box(134 * mm, y_top, bw, bh, "4. 실제 Wet-Lab", "오라클 / Nature 2021", colors.HexColor("#FCE7F3"), ROSE)

    arrow(40 * mm, y_top + bh / 2, 46 * mm, y_top + bh / 2)
    arrow(84 * mm, y_top + bh / 2, 90 * mm, y_top + bh / 2)
    arrow(128 * mm, y_top + bh / 2, 134 * mm, y_top + bh / 2)

    box(114 * mm, y_bot, 58 * mm, 21 * mm, "5A. Fast Loop (Tier 1)", "기준시료 드리프트 보정 + Student-t GP", BG_LIGHT, TEAL)
    box(46 * mm, y_bot, 61 * mm, 21 * mm, "5B. Slow Loop (Tier 3)", "Mixture 순차증거 E_jn + Replication Gate", BG_PURPLE, PURPLE)
    box(2 * mm, y_bot, 38 * mm, 21 * mm, "5C. 생성형 CVAE", "CNN+1D-Conv 물리제약 학습", BG_LIGHT, BLUE)

    arrow(153 * mm, y_top, 153 * mm, y_bot + 21 * mm)
    arrow(114 * mm, y_bot + 10.5 * mm, 107 * mm, y_bot + 10.5 * mm)
    arrow(46 * mm, y_bot + 10.5 * mm, 40 * mm, y_bot + 10.5 * mm)
    arrow(21 * mm, y_bot + 21 * mm, 21 * mm, y_top)
    return d


def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Malgun", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 11 * mm, "LabWorld Master Technical Reference — Every System, Code Module, Algorithm & Result")
    canvas.drawRightString(A4[0] - 18 * mm, 11 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf() -> None:
    st = _styles()
    doc = BaseDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title="LabWorld Master Technical Reference",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=_header_footer)])

    story: list = []

    # =========================================================================
    # CHAPTER 1: PROJECT OVERVIEW, EVOLUTION & CONFIGURATION
    # =========================================================================
    story.append(Paragraph("LabWorld: 자가 진화형 가상 실험실 완전 정복 기술 백서", st["title"]))
    story.append(
        Paragraph(
            "모든 시스템 구조 · 모듈별 코드 해부 · 수학적 알고리즘 · 개발 중 해결한 문제들 · 정량 검증 결과 총정리",
            st["subtitle"],
        )
    )
    story.append(
        _callout_box(
            "<b>이 문서의 목적:</b> 단순히 '무엇을 만들었다'가 아니라, <b>왜 이 아키텍처를 택했는지</b>, "
            "<b>각 파이썬 파일과 클래스가 정확히 어떤 수식과 데이터 구조로 작동하는지</b>, 그리고 <b>개발 과정에서 부딪힌 "
            "수치적 함정(GP 붕괴, 초기 음의 증거 부채, 10D 유한차분 병목, 동적 수식 과적합)을 어떻게 돌파했는지</b>를 "
            "빠짐없이 이해할 수 있도록 작성한 마스터 레퍼런스입니다.",
            st,
            bg=BG_TEAL,
            border=TEAL,
        )
    )
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("Chapter 1. 전체 조감도, 진화 단계(Phase 1~4) 및 하이퍼파라미터", st["h1"]))
    story.append(_architecture_diagram())
    story.append(Paragraph("[그림 1] LabWorld 전체 폐루프: LLM 가상 리허설 → 소수 실제 실험 → 2-Speed 업데이트 + 멀티모달 생성", st["caption"]))

    phase_rows = [
        ["<b>Phase 1</b><br/>핵심 자기진화 백본", "env/wetlab_oracle.py, models/*, agent/selector.py, evolution/evidence.py, revision_gate.py", "불완전한 물리 모델(M0)에서 출발해 드리프트·이상치에 속지 않고 Fast Loop(Student-t GP) + Slow Loop(순차증거·Replication Gate)로 숨은 물리 법칙을 복원."],
        ["<b>Phase 2</b><br/>LLM 에이전트 &amp; 웹 UI", "agent/llm_scientist.py, evolution/llm_hypothesis.py, web/*, scripts/run_llm_loop.py", "Gemini Interactions API(또는 로컬 에이전트)가 도구를 호출해 가상 리허설 후 소수 실험만 실행하고, 알람 시 동적 기호 수식까지 제안·검증."],
        ["<b>Phase 3</b><br/>생성형 멀티모달 &amp; 보정", "env/multimodal.py, models/generative_world_model.py, models/base_physics.py(extra_params)", "수율 스칼라를 넘어 40파장 UV-Vis 스펙트럼 + 20스텝 공정 궤적을 생성하는 PyTorch CVAE 도입 + 동적 수식 상수 복잡도 페널티 보정."],
        ["<b>Phase 4</b><br/>실데이터·CNN·물리제약", "data/download_dataset.py, env/real_dataset_oracle.py, scripts/evaluate_llm_benchmark.py", "Shields et al. (Nature 2021) 1,728건 실제 HTE 데이터 연동 + 16×16 현미경 이미지 2D-CNN + 4중 물리 제약 손실 + 멀티시드 벤치마크."],
    ]
    story.append(_styled_table(["단계", "핵심 파일", "달성 목표 및 추가 역량"], phase_rows, [28 * mm, 64 * mm, 82 * mm], st))
    story.append(Spacer(1, 3 * mm))

    story.append(Paragraph("configs/default.yaml 핵심 설정값과 선택 이유", st["h2"]))
    cfg_rows = [
        ["domain.bounds / reference_point", "[0, 1]^3 / [0.30, 0.30, 0.30]", "3차원 정규화 공정 공간(기질 농도 x1, 온도 x2, 촉매/활성 x3) 및 매 세션 드리프트 측정용 기준 시료."],
        ["oracle.obs_noise_std / outlier_prob", "0.08 / 0.08 (크기 ±[1.8, 3.2])", "현실적인 가우시안 측정 오차(0.08) 위에 8% 확률로 피펫·오염 등 극단적 이상치를 주입해 알고리즘 강건성 시험."],
        ["oracle.drift_*", "linear=0.05, sin=0.25(0.45), rw=0.03", "세션이 진행됨에 따라 선형 노화 + 주기적 습도 변화 + 랜덤워크가 합성된 비정상(non-stationary) 바이어스."],
        ["loop.n_init_points / n_sessions", "12 / 25 (batch=4: opt=2, fals=2)", "Session 0에서 LHS 12점으로 7-파라미터 M0를 안정 보정한 뒤, 매 세션 4건(최적화 2 + 반증 2)씩 총 112건 실행."],
        ["evolution.alpha / evidence_scale", "0.05 / 0.105 (df=3.0)", "전체 Stage 합산 오기각률 상한 5% (Stage 0 임계치 40, Stage 1은 80, Stage 2는 160). 유효 노이즈 0.08√1.5≈0.098보다 살짝 크게 설정."],
        ["evolution.replicate_* / bic_min", "n_rep=2, thresh=0.25, bic_min=2.0", "알람 시 의심 지점 2회 반복 실험. 잔차 크기 ≥ 0.25로 재현되면 결함 확정, 4σ 이상 어긋나면 1회 타이브레이커 추가."],
    ]
    story.append(_styled_table(["설정 키", "기본값", "설계 근거"], cfg_rows, [50 * mm, 44 * mm, 80 * mm], st))

    # =========================================================================
    # CHAPTER 2: ENVIRONMENT LAYER (ORACLES & MULTIMODAL ASSAYS)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Chapter 2. 환경 계층 (env/): 현실을 모사하는 3가지 오라클", st["h1"]))

    story.append(Paragraph("2.1. 합성 Wet-Lab 오라클 (env/wetlab_oracle.py)", st["h2"]))
    story.append(
        Paragraph(
            "에이전트가 정답을 엿보지 못하도록 <b>정보 격리(Information Isolation)</b>를 엄격히 강제했습니다. "
            "오라클이 반환하는 <code>WetLabMeasurement(x, y_raw, session_id, is_reference)</code>에는 오직 날것의 측정값만 담기며, "
            "참값(y_true), 숨은 드리프트(drift), 이상치 여부(is_outlier)는 오직 평가용 <code>oracle.audit_log(OracleAuditRecord)</code>에만 저장됩니다.",
            st["body"],
        )
    )
    story.append(
        _code_box(
            [
                "<b>GroundTruthPhysics.evaluate(X)</b>  — 초기 이론(M0)이 아는 부분 + 숨은 물리 메커니즘:",
                "  f_base(x) = 1.0 + 2.2·x1 + 1.8·x2 + 1.2·x3 - 1.4·x2^2 - 0.8·x3^2   (7개 2차 기저항)",
                "  + [hill_and_interaction / hill_saturation]:  + 2.8 · (x1^8 / (x1^8 + 0.55^8))   (협동적 Hill 포화 스위치)",
                "  + [hill_and_interaction]:                    - 2.6 · x1 · x2                      (고농도·고온 열분해 교호작용)",
                "  * global_optimum(): 21×21×21 조밀 격자 탐색 후 상위 12개 점에서 L-BFGS-B 정밀 최적화 (y* ≈ 6.4267)",
            ],
            st,
        )
    )
    story.append(
        Paragraph(
            "<b>왜 Hill 지수를 4에서 8로 높였는가?</b> 초기 개발 시 <code>x1^4 / (x1^4 + 0.58^4)</code>를 사용했을 때 "
            "3차 다항식(<code>cubic_x1</code>)이 [0, 1] 구간에서 Hill 곡선을 RMSE 0.035 수준으로 흉내 내어 BIC 경쟁에서 <code>hill_x1</code>을 이기는 현상이 발생했습니다. "
            "실제 생화학·촉매의 협동적(Cooperative) 상전이처럼 지수를 8(K=0.55, 진폭 2.8)로 설정하면 2차/3차 다항식 근사 오차가 0.350 / 0.165로 커져 구조적 식별이 명확해집니다.",
            st["body"],
        )
    )

    story.append(Paragraph("2.2. 실제 Nature 2021 HTE 데이터셋 오라클 (env/real_dataset_oracle.py)", st["h2"]))
    story.append(
        Paragraph(
            "합성 수식만으로는 '실제 화학 데이터에서도 작동하는가?'를 증명할 수 없으므로, <b>Shields et al. (<i>Nature</i> 2021, EDBO)</b>의 "
            "Direct Arylation 고처리량 실험(HTE) 실제 데이터셋 <b>1,728건</b>(<code>data/direct_arylation_nature2021.csv</code>)을 연동했습니다.",
            st["body"],
        )
    )
    real_bullets = [
        "<b>3D 연속 제어 공간 매핑:</b> 원본 컬럼 중 <code>Concentration</code> → x1∈[0,1], <code>Temp_C</code> → x2∈[0,1]로 정규화하고, 이산 조합 <code>(Ligand_SMILES, Base_SMILES, Solvent_SMILES)</code>는 실제 평균 수율 순위(empirical catalytic activity)로 정렬해 x3∈[0,1] 연속 축으로 변환했습니다.",
        "<b>스케일링 &amp; 오라클 보간:</b> 실제 수율(0~100%)에 0.06을 곱해 [0, 6.0] 스케일로 맞추고, 중복 좌표를 평균 집계한 뒤 <code>KNeighborsRegressor(n_neighbors=5, weights='distance')</code>를 학습해 어떤 임의의 연속 좌표 [x1, x2, x3] 질의에도 실제 데이터 분포에 충실하고 유계된(bounded) 수율을 반환합니다.",
        "<b>통합 팩토리 (create_oracle):</b> <code>scenario='real_direct_arylation'</code>을 넘기면 <code>RealDatasetOracle</code>을 반환하며, 동일한 <code>WetLabOracle</code> 인터페이스를 상속하므로 드리프트·이상치·기준시료 로직이 100% 그대로 작동합니다.",
    ]
    for b in real_bullets:
        story.append(Paragraph(b, st["bullet"]))

    story.append(Paragraph("2.3. 멀티모달 계측 시뮬레이터 (env/multimodal.py)", st["h2"]))
    story.append(
        Paragraph(
            "LabWorld의 목표인 '스펙트럼·공정로그·이미지를 함께 이해하는 가상 실험실'을 검증하기 위해 <code>MultimodalAssayGenerator</code>는 "
            "모든 실험 조건 X에 대해 물리적으로 일관된 3가지 분석 데이터를 동시에 생성합니다.",
            st["body"],
        )
    )
    mm_gen_rows = [
        ["<b>UV-Vis / PL 스펙트럼</b><br/>(40파장, 400–700 nm)", "주생성물 피크(520+18·x1 nm, 진폭 0.25·y_true) + Hill 응집 피크(615 nm, x1≥0.55 급증) + 열분해 부산물 피크(445 nm, x1·x2 비례) + 기저선.", "노이즈 N(0, 0.02²), 드리프트 0.08·b_t, 이상치 시 +0.35~0.75 스파이크"],
        ["<b>반응 공정 시계열</b><br/>(20스텝, 0–60 min)", "1차 반응 속도식 <code>scale · (1 - exp(-k·t))</code> (k=0.035+0.06·x2+0.05·x3) + 고온·고농도 구간 25분 이후 열분해 감쇠(<code>-0.35·x1·x2·max((t-25)/35, 0)</code>).", "노이즈 N(0, 0.025²), 음수 클리핑, 이상치 시 교란"],
        ["<b>박막 현미경 이미지</b><br/>(16×16 그레이스케일)", "x3에 따른 결정립 주기 패턴 + 수율에 비례한 밝기 + Hill 구간 중앙 도메인 응집(+0.22) + x1·x2 교호작용 구간의 어두운 핀홀 결함(-0.55·x1·x2).", "센서 노이즈 N(0, 0.03²), [0, 1] 클리핑, 이상치 시 ±0.28 노이즈"],
    ]
    story.append(_styled_table(["모달리티", "물리적 생성 메커니즘", "현실 오차 모델"], mm_gen_rows, [38 * mm, 92 * mm, 44 * mm], st))

    # =========================================================================
    # CHAPTER 3: MODELS PART 1 (BASE PHYSICS, EDIT GRAMMAR, DRIFT FILTER)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Chapter 3. 모델 계층 Part 1: 수정 가능한 물리 모델 &amp; 드리프트 필터", st["h1"]))

    story.append(Paragraph("3.1. BasePhysicsModel &amp; Edit Grammar (models/base_physics.py)", st["h2"]))
    story.append(
        Paragraph(
            "초기 이론 M0는 <code>[1, x1, x2, x3, x1^2, x2^2, x3^2]</code> 7개 선형 기저항으로 시작합니다. "
            "모델은 8개의 내장 후보 편집 문법(<code>EDIT_GRAMMAR</code>: <code>hill_x1..x3</code> 3종, <code>interaction_x1_x2/x1_x3/x2_x3</code> 3종, "
            "<code>cubic_x1</code>, <code>exp_decay_x2</code>)과 LLM이 런타임에 추가하는 <code>dynamic_edits</code>를 가집니다.",
            st["body"],
        )
    )
    bp_bullets = [
        "<b>Student-t IRLS (반복 재가중 최소제곱):</b> 선형 가중치 학습 시 이상치에 끌려가지 않도록 매 반복마다 잔차 r_i에 대해 <code>w_i = (ν + 1) / (ν + r_i² / scale²)</code>를 곱해 가중 최소제곱을 15회 이내로 수렴시킵니다.",
        "<b>병목 해결 — Variable Projection (30배 가속!):</b> 초기 구현에서는 Hill 반포화 상수 K와 선형 가중치(총 10개 변수)를 한꺼번에 유한차분 <code>L-BFGS-B</code>로 최적화해 1회 실험 실행에 19.5초(그중 BasePhysicsModel.fit만 17.5초, <code>design_matrix</code> 254,469회 호출)가 걸렸습니다. 이를 <b>비선형 스칼라 K만 7점 그리드 + 1D <code>minimize_scalar</code>로 탐색하고, 고정된 K에 대해서는 선형 가중치를 IRLS로 즉시 닫힌 형태 풀이</b>하는 Variable Projection으로 바꿔 전체 런타임을 대폭 단축했습니다.",
        "<b>보안 AST 컴파일러 (safe_compile_expression):</b> LLM이 생성한 수식 문자열을 <code>ast.parse(..., mode='eval')</code>로 파싱해 오직 <code>x1, x2, x3</code>, 사칙연산/거듭제곱(지수 ≤ 12), 안전 수학 함수(<code>exp, log, sqrt, sin, cos, tanh, abs, clip, maximum, minimum</code>)만 허용하며 <code>__import__</code>, 속성 접근, 람다 등은 즉시 <code>ValueError</code>로 차단합니다.",
        "<b>동적 수식 복잡도 보정 (_count_nontrivial_constants):</b> LLM이 제안한 <code>tanh(6 * (x1 - 0.55))</code>는 실질적으로 기울기(6)와 중심(0.55) 2개 상수가 하드코딩되어 있는데, 이를 단순 1개 파라미터로 치면 2개 파라미터(진폭+K)를 학습하는 정답 <code>hill_x1</code>을 BIC로 이겨버리는 문제가 있었습니다. <code>{0, 1, 2, -1}</code>이 아닌 상수 개수(최대 +2)를 <code>extra_params</code>에 합산해 공정한 BIC 경쟁을 보장합니다.",
    ]
    for b in bp_bullets:
        story.append(Paragraph(b, st["bullet"]))

    story.append(Paragraph("3.2. 기준 시료 기반 세션 드리프트 필터 (models/drift_filter.py)", st["h2"]))
    story.append(
        Paragraph(
            "매 세션 t 시작 시 <code>SessionDriftFilter.update_session(session_id, ref_measurements)</code>가 호출됩니다. "
            "보증된 기준값 y_ref* 대비 편차 <code>d_k = y_ref,k - y_ref*</code>를 구하고, 이전 최대 5개 세션의 선형 추세 외삽값 <code>b_pred</code>를 계산합니다.",
            st["body"],
        )
    )
    story.append(
        _code_box(
            [
                "<b>기준 시료 개수 m에 따른 강건 추정 규칙:</b>",
                "  • m ≥ 3 : 중앙값 <code>median(d)</code> 채택",
                "  • m == 2: 두 측정값 차이 |d_0 - d_1| > 4σ·√2 (= 4 × 0.08 × 1.414 ≈ 0.45) 이면 하나가 이상치에 오염된 것!",
                "            → 추세 외삽값 b_pred에 더 가까운 쪽을 선택 (이상치 리플리케이트 즉각 폐기). 정상 범위면 평균 (d_0 + d_1)/2 (지연 0!).",
                "  • m == 1: |d_0 - b_pred| > 1.0 이면 혁신량(innovation)을 1.0으로 Huber 클리핑.",
                "  • 보정: <code>y_corr = y_raw - b_hat_t</code> (이 보정값이 이후 모든 GP, 순차증거, BIC에 사용됨)",
            ],
            st,
        )
    )

    # =========================================================================
    # CHAPTER 4: MODELS PART 2 (STUDENT-T GP, WORLD MODEL, CNN CVAE)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Chapter 4. 모델 계층 Part 2: Fast Loop GP &amp; CNN 물리제약 생성형 월드모델", st["h1"]))

    story.append(Paragraph("4.1. Student-t Variational EM 잔차 GP (models/residual_gp.py)", st["h2"]))
    story.append(
        Paragraph(
            "Fast Loop는 Base Physics Model의 가중치를 동결한 채 잔차 <code>r_i = y_corr,i - f_base(x_i)</code>만 학습합니다. "
            "커널은 차원별 길이 스케일(ARD)을 갖는 <b>Matérn-5/2</b>이며, 중복 입력 행에서도 Cholesky 분해가 깨지지 않도록 적응형 지터(<code>1e-6 → 1e-2</code> + 고유값 클리핑 폴백)를 적용했습니다.",
            st["body"],
        )
    )
    story.append(
        _callout_box(
            "<b>개발 중 해결한 핵심 함정 — GP Signal Collapse 현상:</b><br/>"
            "초기에는 L-BFGS-B 목적함수 안에서 Variational EM을 동시에 돌렸더니, 옵티마이저가 <code>signal_var → 0.03²</code>, "
            "<code>noise_std → 0.04</code>로 줄여서 모든 잔차 포인트를 이상치(λ_i ≈ 0.00015)로 취급해 버리는 '신호 붕괴'가 발생했습니다(RMSE=2.80).<br/>"
            "<b>해결책:</b> ① MAD(중앙값 절대 편차)로 초기 스케일을 강건하게 잡고, ② M-step(L-BFGS-B) 동안에는 λ_i를 <b>고정</b>(<code>_nlml_fixed_lambdas</code>)하며, "
            "③ E-step에서 λ_i = (ν+1)/(ν + ((r_i-μ_i)² + v_i)/σ_n²)를 업데이트하는 <b>진짜 교대(Alternating) EM 3회 루프</b>로 수정하고, σ_n 상한을 0.35로 제한해 붕괴를 완전히 제거했습니다.",
            st,
            bg=BG_AMBER,
            border=AMBER,
        )
    )
    story.append(Spacer(1, 3 * mm))

    story.append(Paragraph("4.2. 통합 VirtualLabWorldModel (models/world_model.py)", st["h2"]))
    story.append(
        Paragraph(
            "<code>VirtualLabWorldModel</code>은 Base Model + Residual GP + Drift Filter + 관측 저장소(<code>_active_mask</code> 포함)를 관리합니다. "
            "예측 시에는 <code>mean = base_mean + res_mean</code>, <code>std = res_std</code>를 반환하며, "
            "<code>mark_dismissed_outlier(idx)</code>가 호출되면 Replication Gate가 폐기한 일회성 이상치를 즉시 비활성화합니다. "
            "구조 개정(<code>revise_structure(new_edit)</code>) 시에는 Base Model을 업그레이드·재적합한 뒤 <code>residual_model.reset()</code>으로 Fast Loop를 초기화하고 새로운(작아진) 잔차만 다시 학습합니다.",
            st["body"],
        )
    )

    story.append(Paragraph("4.3. PyTorch CNN+1D-Conv 물리제약 생성형 CVAE (models/generative_world_model.py)", st["h2"]))
    story.append(
        Paragraph(
            "LabWorld 비전의 핵심인 '모든 실험 데이터의 단일 잠재공간 통합 표현 및 생성형 리허설'을 구현한 신경망 모듈입니다.",
            st["body"],
        )
    )
    cvae_rows = [
        ["<b>1D-Conv 스펙트럼 인코더</b>", "Conv1d(1→8, k=5) → SiLU → AdaptiveAvgPool1d(4) → 32D", "445nm·520nm·615nm 피크 형상과 이동을 위치 불변적으로 추출"],
        ["<b>2D-CNN 현미경 인코더</b>", "Conv2d(1→8, k=3, s=2) → SiLU → Conv2d(8→16) → Pool → 16D", "16×16 박막 결정립 균일도와 어두운 핀홀 결함 패턴 추출"],
        ["<b>공정 &amp; 융합 인코더</b>", "Process Linear(20→16) + [x(3), spec(32), proc(16), img(16), y(1)]=68D → z∈R^8", "조건·스펙트럼·공정·이미지·수율을 하나의 8차원 잠재공간에 통합"],
        ["<b>조건부 사전분포 p(z|x)</b>", "MLP(3→48→32) → (prior_μ, prior_logvar) ∈ R^8", "가상 리허설 시 실제 계측 데이터 없이 조건 x만으로 잠재벡터 z 샘플링"],
        ["<b>4-헤드 멀티모달 디코더</b>", "Trunk(11→64→64) → Spectrum(40), Process(20), Image(64→128→256, Sigmoid), Yield(1)", "잠재 샘플 N=12개를 디코딩해 평균과 ±2σ 생성 불확실성 밴드 산출"],
    ]
    story.append(_styled_table(["컴포넌트", "신경망 구조", "역할"], cvae_rows, [40 * mm, 68 * mm, 66 * mm], st))
    story.append(Spacer(1, 2.5 * mm))
    story.append(
        _code_box(
            [
                "<b>4중 물리 제약 손실 + 이상치 강건 Huber(SmoothL1) 목적함수 (fit_online):</b>",
                "  L_total = SmoothL1(s_hat, S) + SmoothL1(p_hat, P) + 2.0·SmoothL1(i_hat, I) + 0.5·L_prior + 0.05·KL(q||p)",
                "          + 0.30 · [ReLU(-s_prior).mean() + ReLU(-p_prior).mean()]          # ① 비음수 제약 (흡광도·전환율 ≥ 0)",
                "          + 0.20 · mean((s_prior[:,2:] - 2·s_prior[:,1:-1] + s_prior[:,:-2])^2)  # ② 스펙트럼 2차 미분 평활도",
                "          + 0.40 · mean(p_prior[:, 0]^2)                                         # ③ t=0 초기 전환율=0 경계조건",
                "          + 0.25 · SmoothL1(y_prior, y_corr / 6.0)                               # ④ 잠재공간-수율 Beer-Lambert 일관성",
            ],
            st,
        )
    )

    # =========================================================================
    # CHAPTER 5: AGENT LAYER (SELECTOR & LLM SCIENTIST)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Chapter 5. 에이전트 계층: 이중 목적 선택기 &amp; LLM 과학자", st["h1"]))

    story.append(Paragraph("5.1. DualPurposeSelector (agent/selector.py)", st["h2"]))
    story.append(
        Paragraph(
            "매 라운드 Sobol 준난수 전역 샘플(~850개)과 현재 상위 5개 관측점 주변 국소 섭동(~150개)을 합쳐 <b>1,000개 후보 풀</b>을 가상 리허설합니다. "
            "Replication Gate가 반복 실험을 요청한 경우 해당 슬롯을 최우선 배정하고, 남은 예산을 아래 두 슬롯으로 나눕니다.",
            st["body"],
        )
    )
    sel_bullets = [
        "<b>최적화 슬롯 (Optimization — qNEI / UCB):</b> 이상치에 속지 않기 위해 관측된 날것 y_raw의 최댓값이 아니라 월드모델 사후 평균의 최댓값 <code>best_f = max(WM.predict(X_act).mean)</code>을 Incumbent로 삼아 Expected Improvement(EI)를 계산합니다. 배치 내 여러 슬롯이 같은 점에 몰리지 않도록 하나를 뽑을 때마다 Matérn-5/2 상관 계수 기반 <b>Kriging Believer 분산 감소</b>를 적용해 다양성을 보장합니다.",
        "<b>반증 슬롯 (Falsification):</b> 현재 모델 M_j와 각 단일 편집 확장 모델 {M_j ⊕ e}를 누적 데이터에 적합하고, BIC 개선폭의 Softmax 가중치 w_e를 구합니다. 각 후보 x의 점수 = <code>0.65 · 정규화(∑ w_e |f_{M_j⊕e}(x) - f_{M_j}(x)|) + 0.35 · 정규화(|μ_res(x)| + 1.5·σ_res(x))</code>에 <b>이력 참신성(<code>hist_novelty = 1 - 0.85·exp(-(d_min/0.16)²)</code>)</b>을 곱합니다.",
        "<b>왜 이력 참신성(hist_novelty)을 추가했는가?</b> 이 항목이 없을 때는 Stage 1에서 최적화와 반증 슬롯이 모두 좁은 x1 영역 2~3곳에만 집중되어, 짧은 suffix 윈도우에 갇힌 9-파라미터 <code>null_mle</code>가 그 점들을 0 잔차로 보간(overfit)해 버려 두 번째 메커니즘 발견이 지연되는 현상을 완벽히 해결했습니다.",
    ]
    for b in sel_bullets:
        story.append(Paragraph(b, st["bullet"]))

    story.append(Paragraph("5.2. LLMScientistAgent &amp; VirtualLabTools (agent/llm_scientist.py)", st["h2"]))
    story.append(
        Paragraph(
            "실제 연구자의 사고 과정을 그대로 모사하여 LLM이 월드모델을 도구(Tool Calling)로 직접 조작하게 만든 에이전트 계층입니다.",
            st["body"],
        )
    )
    tool_rows = [
        ["<code>inspect_world_model()</code>", "현재 활성 물리 구조, 관측치 수, 최고 수율 조건, 순차 증거 E_jn, Replication Gate 대기 상태 조회"],
        ["<code>rehearse_in_silico(protocols)</code>", "최대 50개 [x1,x2,x3] 조건을 가상 실험실에서 0원으로 시뮬레이션해 pred_mean, pred_std, base_mean, res_mean, 구조 충돌도 반환"],
        ["<code>get_bo_suggestions(n_opt, n_fals)</code>", "DualPurposeSelector가 계산한 정량적 qNEI 최적화 후보 및 반증 후보를 참고 기준점으로 제공"],
        ["<code>submit_real_experiments(exps, hyp, sum)</code>", "[0,1]^3 경계 검증 + Replication Gate 강제 오버라이드 준수 + 한국어 가설·리허설 요약·프로토콜별 선택 근거 최종 제출"],
    ]
    story.append(_styled_table(["도구 이름", "기능 및 반환 정보"], tool_rows, [58 * mm, 116 * mm], st))
    story.append(Spacer(1, 2.5 * mm))
    story.append(
        Paragraph(
            "<b>Gemini Interactions API 멀티턴 루프 &amp; 로컬 폴백:</b> <code>mode='gemini'</code> 또는 <code>'auto'</code>(API 키 존재 시)에서는 "
            "<code>client.interactions.create(model=..., tools=TOOL_DECLARATIONS)</code>를 호출한 뒤, 응답의 <code>function_call</code> 스텝마다 "
            "로컬 도구를 실행해 <code>previous_interaction_id</code>와 함께 <code>function_result</code>를 돌려주는 루프를 최대 6턴 수행합니다. "
            "API 키가 없거나 <code>mode='local'</code>이면 <code>_plan_local</code>이 동일한 4단계 도구 호출(전역 32 + 국소 16 + BO 제안 = 52회 가상 리허설)과 "
            "한국어 가설·근거 생성을 수행합니다.",
            st["body"],
        )
    )

    # =========================================================================
    # CHAPTER 6: EVOLUTION & DEFENSE ENGINE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Chapter 6. 진화·방어 엔진: 상시 유효 순차 증거 &amp; Replication Gate", st["h1"]))

    story.append(Paragraph("6.1. Mixture-of-Start-Times 순차 증거 (evolution/evidence.py)", st["h2"]))
    story.append(
        Paragraph(
            "매 라운드 데이터가 들어올 때마다 '현재 모델 클래스 M_j를 기각해야 하는가?'를 검정합니다. "
            "핵심 불변식(Predictability Invariant)은 새로운 배치 y_new를 관측하기 <b>직전</b>에 오직 과거 데이터 D_{t-1}만으로 "
            "예측 대립 밀도 <code>q_t(y|x)</code>를 먼저 고정(<code>prepare_predictable_alternative</code>)해야 한다는 점입니다.",
            st["body"],
        )
    )
    story.append(
        _code_box(
            [
                "<b>예측 대립 혼합 밀도 q_t(y|x) 구성 (관측 전 D_{t-1} 기반):</b>",
                "  • N ≥ param_count + 3:  0.35 · p_WM(y|x)  +  0.15 · p_curr(y|x) [방어 앵커]  +  0.50 · ∑ w_e · p_{M_j⊕e}(y|x)",
                "  • 초기 소표본 구간:      0.50 · p_WM(y|x)  +  0.50 · p_curr(y|x)   (과적합 방지)",
                "  • 모든 성분은 null_mle와 <b>완전히 동일한 Student-t(ν=3, scale=0.105)</b> 사용 → 이상치 1개가 공짜 로그우도 보너스를 얻지 못함!",
                "",
                "<b>Horizon-free Mixture-of-Start-Times E-Process (왜 단일 시작점이 아닌가?):</b>",
                "  단일 시작점(Session 1부터 누적)은 초기 소표본(N &lt; 7) 때 null_mle가 데이터를 완벽 보간해 log_E = -56 ~ -76 nats의 깊은 빚을 남겼습니다.",
                "  이를 해결하기 위해 모든 라운드 시작점 r별 suffix(표본 수 ≥ max(4, param_count))에 대한 Profile E-value를 가중합합니다:",
                "      E_bar_{j,n} = ∑_{r: n_suf(r) ≥ m_min}  [ 1 / ((r+1)(r+2)) ] · ( ∏_{i∈suf(r)} q_i(y_i|x_i) ) / sup_{θ∈M_j} ∏_{i∈suf(r)} p_θ(y_i|x_i)",
                "  각 suffix E^{(r)}의 기대값 ≤ 1 이고 가중치 합 ≤ 1 이므로 Ville 부등식 P_{H0}(∃n: E_bar_{j,n} ≥ 1/α_j) ≤ α_j 가 엄격히 성립합니다!",
            ],
            st,
        )
    )

    story.append(Paragraph("6.2. Replication Gate &amp; 동적 구조 개정 (evolution/revision_gate.py, llm_hypothesis.py)", st["h2"]))
    gate_steps = [
        "<b>1) 알람 &amp; 의심 지점 선정 (MONITORING):</b> E_bar ≥ 1/α_j (Stage 0=40, Stage 1=80, Stage 2=160) 도달 시 즉시 수정하지 않고 <code>PENDING_REPLICATION</code>으로 전이. 전체 이력 기준 모델 m_ref를 적합해 <code>max(log_ratio_i, 0) × min(|ref_res_i|, 1.5)</code>가 가장 큰 지점을 의심 지점(x_suspect)으로 지목합니다.",
        "<b>2) 반복 실험 &amp; 판별 (PENDING_REPLICATION):</b> 다음 배치에서 x_suspect를 2회 반복 측정합니다. 두 리플리케이트 차이가 4σ(=0.32)보다 크면 1회 타이브레이커를 추가 예약합니다. 과반수가 원 잔차와 같은 부호 &amp; |r| ≥ 0.25이거나, 2회 이상이 4σ 이내로 뭉쳐 같은 부호 &amp; |r| ≥ 0.25이면 <b>진짜 물리 결함 확정(REPLICATION_CONFIRMED)</b>, 그렇지 않으면 <b>일회성 이상치 폐기(REPLICATION_DISMISSED)</b>로 처리하고 해당 관측치를 윈도우와 월드모델에서 비활성화합니다.",
        "<b>3) 구조 개정 &amp; 동적 LLM 가설 (STRUCTURAL_REVISION):</b> 결함 확정 시 <code>LLMHypothesisGenerator</code>가 구간별 중앙 잔차 요약을 바탕으로 Gemini 또는 로컬 기호 라이브러리에서 최대 3개 후보를 제안하고, 내장 8종 + 동적 후보 중 <code>BIC(M_j⊕e) - BIC(M_j) ≥ 2.0</code>인 최고 모델로 Base Model을 업그레이드한 뒤 <code>evidence_tracker.advance_stage()</code>로 Stage를 +1 올립니다.",
    ]
    for g in gate_steps:
        story.append(Paragraph(g, st["bullet"]))

    # =========================================================================
    # CHAPTER 7: WEB UI, SCRIPTS & TEST SUITE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Chapter 7. 인터랙티브 웹 UI, 실행 스크립트 및 전체 테스트 해부", st["h1"]))

    story.append(Paragraph("7.1. FastAPI + 순수 Canvas 인터랙티브 웹 대시보드 (web/)", st["h2"]))
    web_rows = [
        ["<code>web/lab_session.py</code><br/>(InteractiveLabSession)", "<code>threading.Lock</code>으로 보호되는 상태 관리 세션. 초기화 시 Session 0(12점) 보정과 CVAE 초기 학습을 마친 상태로 대기하며, 수동 Wet-Lab 실행과 LLM 1~10라운드 실행, 25×25 히트맵 슬라이스 계산을 제공."],
        ["<code>web/server.py</code><br/>(FastAPI App)", "<code>GET /</code> (HTML), <code>GET /api/state</code>, <code>POST /api/reset</code>, <code>POST /api/rehearse</code>, <code>GET /api/heatmap</code>, <code>POST /api/wetlab/run</code>, <code>POST /api/agent/step</code> 7개 엔드포인트 제공."],
        ["<code>web/static/index.html</code>", "외부 CDN 없이 오프라인에서도 동작하는 한국어 대시보드. 3개 슬라이더 &amp; 클릭 가능 2D 히트맵, 스펙트럼(400-700nm ±2σ), 공정 궤적(0-60min ±2σ), 16×16 CNN 현미경 이미지, AI 과학자 추론 로그, RMSE/순차증거/드리프트 실시간 3차트 제공."],
    ]
    story.append(_styled_table(["파일", "구현 내용"], web_rows, [48 * mm, 126 * mm], st))
    story.append(Spacer(1, 3 * mm))

    story.append(Paragraph("7.2. 실행 스크립트 (scripts/) 및 20개 자동 테스트 (tests/)", st["h2"]))
    scr_rows = [
        ["<code>scripts/run_loop.py</code>", "결정론적 <code>DualPurposeSelector</code> 기반 단일 폐루프 실행 및 4-패널 진단 그래프 생성."],
        ["<code>scripts/evaluate_baselines.py</code>", "6가지 조건(Full Lab, Fast Loop Only, Opt Only, No Drift Filter, Naive Gaussian, Null Control)을 다수 시드로 실행·비교."],
        ["<code>scripts/run_llm_loop.py</code>", "<code>LLMScientistAgent</code> + <code>LLMHypothesisGenerator</code>가 주도하는 전체 AI 과학자 폐루프 실행 및 한국어 추론 로그 저장."],
        ["<code>scripts/evaluate_llm_benchmark.py</code>", "합성 물리 + 실제 Nature 2021 HTE + CNN/물리제약 멀티모달 RMSE + Gemini 4(API 키 있을 시) 통합 정량 벤치마크."],
        ["<code>tests/test_mvp.py</code> (8개)", "오라클 결정론/비누수, 드리프트 필터 이상치 방어, Student-t GP vs Gaussian GP, BIC 복원, Null 오기각 ≤5%, Replication Gate, 폐루프 통합 검증."],
        ["<code>tests/test_phase2.py</code> (5개)", "AST 보안 차단, 동적 가설+Gate 연동, 로컬 AI 과학자 &amp; Replication 우선 배정, 모의 Gemini 멀티턴 Function Calling, FastAPI 7개 엔드포인트 검증."],
        ["<code>tests/test_phase3.py</code> (4개)", "동적 수식 복잡도 보정(tanh vs hill), 멀티모달 피크 물리, PyTorch CVAE 온라인 학습 RMSE 감소, 웹 멀티모달 리허설 통합 검증."],
        ["<code>tests/test_phase4.py</code> (3개)", "Nature 2021 1,728건 로드/측정, 16×16 CNN 이미지 RMSE 감소 &amp; t=0/비음수 물리 제약 준수, 웹 실데이터·이미지 통합 검증."],
    ]
    story.append(_styled_table(["스크립트 / 테스트", "검증 및 수행 범위"], scr_rows, [56 * mm, 118 * mm], st))

    # =========================================================================
    # CHAPTER 8: QUANTITATIVE RESULTS & GRAPHS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Chapter 8. 실측 검증 결과 &amp; 진단 그래프 심층 해석", st["h1"]))

    res_rows = [
        ["<b>Full Self-Evolving Lab</b>", "0.044 ± 0.004", "0.001 ± 0.001", "0.059", "<b>80% (4/5)</b>", "<b>0% (0/5)</b>"],
        ["Fast Loop Only (진화 없음)", "0.091 ± 0.010", "0.004 ± 0.004", "0.059", "0%", "0%"],
        ["No Falsification (최적화만)", "0.635 ± 0.113", "0.000 ± 0.000", "0.059", "0%", "0%"],
        ["No Drift Filter (보정 없음)", "0.505 ± 0.056", "0.000 ± 0.000", "0.661", "0%", "0%"],
        ["Naive Gaussian (무방어)", "0.515 ± 0.076", "0.002 ± 0.001", "0.661", "20%", "80% (오개정)"],
        ["<b>Null Control</b> (초기=정답)", "0.053 ± 0.004", "0.003 ± 0.001", "0.059", "<b>100% (유지)</b>", "<b>0% (0/5)</b>"],
    ]
    story.append(
        _styled_table(
            ["방법 (5 Seeds × 25 Sessions)", "Test RMSE", "Simple Regret", "Drift RMSE", "정확 복원율", "오개정률"],
            res_rows,
            [50 * mm, 26 * mm, 26 * mm, 21 * mm, 25 * mm, 26 * mm],
            st,
        )
    )
    story.append(Spacer(1, 2.5 * mm))
    fig1 = PROJECT_ROOT / "results" / "single_run_diagnostics.png"
    if fig1.exists():
        story.append(Image(str(fig1), width=164 * mm, height=104 * mm))
        story.append(Paragraph("[그림 2] Seed=42 단일 폐루프: Fast Loop가 12세션 전에도 오차를 0.63→0.12로 낮추고, S13(+hill_x1)·S22(+interaction_x1_x2)에서 구조 진화 후 Base RMSE 0.042 달성", st["caption"]))

    story.append(PageBreak())
    fig2 = PROJECT_ROOT / "results" / "baseline_comparison.png"
    if fig2.exists():
        story.append(Image(str(fig2), width=164 * mm, height=104 * mm))
        story.append(Paragraph("[그림 3] 5-시드 어블레이션: 반증 슬롯이 없으면(보라색) RMSE가 0.635에 머무르고, 무방어(주황색)는 오개정률 80% 발생. Full Lab은 Null Control 0% 오개정 달성", st["caption"]))

    p4_rows = [
        ["Deterministic BO (합성)", "executed", "0.0798", "0.0014", "0", "0.1047", "0.0990", "0.0821", "0.0334"],
        ["Local Scientist (합성)", "executed", "0.0798", "0.0014", "780", "0.1047", "0.0990", "0.0821", "0.0334"],
        ["Local Scientist (Nature 2021)", "executed", "0.3311", "0.4266", "780", "0.0799", "0.1784", "0.0698", "0.0201"],
        ["25세션 LLM 폐루프 (seed=42)", "executed", "<b>0.0468</b>", "<b>5.8e-6</b>", "<b>1,300</b>", "-", "-", "-", "-"],
    ]
    story.append(
        _styled_table(
            ["Phase 4 벤치마크 (3 Seeds × 15 Sessions)", "상태", "Test RMSE", "Regret", "가상리허설", "Spec RMSE", "Proc RMSE", "Img RMSE", "t=0 오차"],
            p4_rows,
            [44 * mm, 18 * mm, 17 * mm, 15 * mm, 18 * mm, 16 * mm, 16 * mm, 15 * mm, 15 * mm],
            st,
        )
    )
    fig3 = PROJECT_ROOT / "results" / "llm_benchmark_comparison.png"
    if fig3.exists():
        story.append(Spacer(1, 2 * mm))
        story.append(Image(str(fig3), width=164 * mm, height=56 * mm))
        story.append(Paragraph("[그림 4] Phase 4 정량 벤치마크: 실제 Nature 2021 데이터셋 위에서도 멀티모달 스펙트럼(0.080)·현미경 이미지(0.070) 오차 및 t=0 물리 경계 오차(0.020) 우수", st["caption"]))

    # =========================================================================
    # CHAPTER 9: MODEL SELECTION & EXECUTION CHEATSHEET
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Chapter 9. 모델 선택 가이드 &amp; 실전 실행 치트시트", st["h1"]))

    model_rows = [
        ["<b>Gemini 4 Hydrogen</b><br/>(gemini-4-hydrogen)", "빠르고 균형 잡힌 기본 에이전트 모델", "<b>[현재 IDE &amp; 웹 UI 추천]</b> 일상 코딩, 웹 UI 실시간 1~5라운드 실험, 멀티턴 Tool Calling(<i>rehearse_in_silico</i>)에 가장 쾌적함."],
        ["<b>Gemini 4 Neon</b><br/>(gemini-4-neon)", "고지능 + 빠른 종단간 완료", "<b>[논문 가설/벤치마크 추천]</b> 복잡한 잔차 패턴에서 새로운 기호 수식 제안(<i>LLMHypothesisGenerator</i>) 및 정량 평가 비교용."],
        ["<b>Gemini 4 Argon</b><br/>(gemini-4-argon)", "고효율 인터랙티브 추론", "월 $10 크레딧 절약이 필요할 때 25세션 다중 시드 반복 실험에 적합."],
        ["<b>Gemini 4 Carbon</b><br/>(gemini-4-carbon)", "최강 프론티어 추론 모델", "대규모 아키텍처 리팩토링이나 매우 난해한 다변수 물리식 유도 시 선택."],
    ]
    story.append(_styled_table(["모델명", "성격", "추천 용도"], model_rows, [40 * mm, 46 * mm, 88 * mm], st))
    story.append(Spacer(1, 3 * mm))

    story.append(
        _callout_box(
            "<b>Google AI Pro 월 $10 크레딧 연결 요약:</b> 본인 개인 @gmail.com 계정으로 <code>aistudio.google.com</code> 로그인 → "
            "좌측 메뉴/Billing에서 <i>Claim free API credits</i>로 Google Developer Program 연동 → Billing 선불(Prepay, 최소 $5) 활성화 시 "
            "프로모션 $10 크레딧이 먼저 차감됩니다. 무료 티어 키만으로도 즉시 테스트 가능합니다.",
            st,
            bg=BG_BLUE,
            border=BLUE,
        )
    )
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("핵심 실행 명령어 (PowerShell)", st["h2"]))
    story.append(
        _code_box(
            [
                "# 1. 전체 단위·통합 테스트 (Phase 1~4 총 20개)",
                "cd c:\\Users\\suwon\\Downloads\\Mini_lab\\labworld-mvp",
                "python -m unittest discover -s tests -v",
                "",
                "# 2. LLM 과학자 25세션 폐루프 실행 (가상 리허설 1,300회 → 실제 112회)",
                "python scripts/run_llm_loop.py --sessions 25 --seed 42 --mode local",
                "",
                "# 3. 실제 Gemini 4 API 키를 연결한 멀티시드 정량 벤치마크 (Nature 2021 포함)",
                "$env:GEMINI_API_KEY=\"발급받은_API_키\"",
                "python scripts/evaluate_llm_benchmark.py --seeds 3 --sessions 15 --gemini-model gemini-4-neon",
                "",
                "# 4. 인터랙티브 웹 UI 실행 (브라우저에서 http://127.0.0.1:8000 접속)",
                "python -m uvicorn web.server:app --host 127.0.0.1 --port 8000",
            ],
            st,
        )
    )

    doc.build(story)
    print(f"Generated Master PDF: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    build_pdf()
