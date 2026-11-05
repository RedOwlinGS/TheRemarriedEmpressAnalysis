# -*- coding: utf-8 -*-
"""재혼 황후 · 초점화자(focalizer) 분석 (재현 코드)

실행:  python 초점화자_분석.py
입력:  data/재혼황후_회차별_원자료.csv
출력:  data/장면_초점화자_정제.csv, outputs/초점화자01~06_*.png,
       보고서_구성요소_인터랙티브/(초점화자 그래프 HTML 6개·표 HTML 4개), 표는 화면에 출력
"""


# # 재혼 황후 · 초점화자(focalizer) 분석 (재현 코드)
#
# 각 장면의 **초점화자**(그 장면을 바라보는 시점의 인물)를 회차별로 정리해, 인물별 시점 분포와
# 장면 진행에 따른 시점 변화, 그리고 서사 시기별 시점 비중을 재현한다.
#
# **분석 순서**
# 1. 원자료 CSV의 인물 5개 열(나비에~기타)을 장면 단위로 파싱·검증 → 정제 CSV
# 2. 초점화자 빈도 (원그래프: 균등 / 분량 가중)
# 3. 장면 진행에 따른 초점화자 변화 (시퀀스 스트립: 균등 / 가중)
# 4. 장면(사건) 기준 시퀀스 (같은 사건=같은 색; 전체 / 구간 분할)
# 5. 서사 시기(1·2·3기)별 초점화자 비중 비교 (분량 가중)
# 6. 보고서용 인터랙티브 그래프·표(HTML) 생성
#
# **데이터** — `data/재혼황후_회차별_원자료.csv` 하나만 사용한다. 이 원자료는 `회차 · 제목 · 일자 · 나비에 · 하인리 · 소비에슈 · 라스타 · 기타 · 댓글수(…)` 열로 구성되며, 이 분석은 `회차` 와 인물 5개 열만 읽는다.
#
# **입력 열 규칙** — 나비에·하인리·소비에슈·라스타·기타 각 셀에 그 인물이 초점화자인
# 장면이 `순서번호. 장면이름` 형태로 `/`로 구분되어 있고, 기타만 `순서번호. (세부인물) 장면이름`.
# - 한 장면은 초점화자 한 명의 열에만 적는다(두 인물이 함께 초점화하는 장면도 한 열).
# - 기타의 세부인물을 특정할 수 없으면 `(기타)`, 두 명이면 `(A, B)`로 적는다. `(A, B)` 장면의 비중은
#   두 사람에게 1/2씩 나누고, 원그래프 분리 기준(20회)을 셀 때는 각자 1회로 센다.
# - 파싱 직후 원자료 입력 오류(순서번호 중복·공백, `/` 누락 등)를 검증해 출력한다.
#
# **분량 가중치** = 1 / (그 회차의 장면 수). 회차마다 총합 1로 고정되어, 장면이 많은 회차의 개별
# 장면 비중이 작아진다.


# 의존 라이브러리 설치(처음 한 번):  pip install -r requirements.txt


import re, os, colorsys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")             # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

def set_korean_font():
    for c in ["Malgun Gothic","AppleGothic","Apple SD Gothic Neo","NanumGothic",
              "Noto Sans CJK KR","Noto Sans KR","Noto Sans CJK JP","UnDotum","Gulim"]:
        if c in {f.name for f in fm.fontManager.ttflist}:
            plt.rcParams["font.family"]=c; print("한글 폰트 사용:",c); break
    else:
        print("[경고] 한글 폰트를 찾지 못했습니다. NanumGothic 등을 설치하세요.")
    plt.rcParams["axes.unicode_minus"]=False
set_korean_font()


# ── 경로 설정 ──────────────────────────────────────────────────
# 이 파일이 있는 폴더를 기준으로 한다(어느 위치에서 실행해도 같다).
try:
    BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:                      # Jupyter 등에 붙여 넣어 실행한 경우
    BASE = os.getcwd()
DATA_DIR = os.path.join(BASE, "data")
RAW_NAME = "재혼황후_회차별_원자료.csv"

def find_raw_csv(data_dir, name):
    """data/ 의 원자료를 찾는다. 이름이 다르면 data/ 안의 (정제 CSV가 아닌) CSV 하나를 쓴다."""
    p = os.path.join(data_dir, name)
    if os.path.exists(p):
        return p
    cands = [f for f in os.listdir(data_dir) if f.lower().endswith(".csv") and "정제" not in f]
    if len(cands) == 1:
        return os.path.join(data_dir, cands[0])
    raise FileNotFoundError(f"{data_dir} 에서 원자료 CSV를 찾지 못했습니다. 후보: {cands}")

RAW_CSV = find_raw_csv(DATA_DIR, RAW_NAME)          # 원자료 CSV (단일 입력)
OUTDIR  = os.path.join(BASE, "outputs")             # 그래프 저장 폴더
os.makedirs(OUTDIR, exist_ok=True)
print("원자료:", RAW_CSV)
print("그래프 저장 폴더:", OUTDIR)
SCENES_CSV = os.path.join(DATA_DIR, "장면_초점화자_정제.csv")   # 파생 데이터 저장 위치

CHAR_COLS = ["나비에","하인리","소비에슈","라스타","기타"]
# 인물 대표색 (그래프 2·원그래프 공통)
CHAR_COLOR = {"나비에":"#2a78d6","하인리":"#eb6834","소비에슈":"#1baf7a",
              "라스타":"#e87ba4","기타":"#898781"}
INK, SUB, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


# ## 1. 파싱·검증 — 원자료 CSV → 장면 단위 표
#
# `순서번호. (세부인물) 장면이름` 을 분해한다. 번호가 빠진 항목은 그 회차의 최대 순서 다음 번호로,
# 쉼표(`,`)로 잘못 쓰인 구분자는 정상 처리한다. `장면사건` 은 뒤 일련번호·괄호주석을 뗀 사건 단위 이름이다.
# 연속 공백은 하나로 줄이고 장면 이름 끝의 마침표는 뗀다. 파싱 후 `validate_scenes` 가 입력 오류를 출력한다
# (정상이면 "문제 0건").


def norm(s):
    """연속 공백을 하나로 줄이고 앞뒤 공백을 뗀다."""
    return re.sub(r"\s+", " ", str(s)).strip()

def strip_event(name):
    """장면 이름에서 끝의 (괄호)와 일련번호를 떼어 '사건' 단위 이름을 만든다."""
    s = re.sub(r"\s*\([^()]*\)\s*$", "", name)   # 끝 괄호 제거
    s = re.sub(r"\s*\d+\s*$", "", s)              # 끝 숫자 제거
    return s.strip() or name.strip()

def parse_scenes(path):
    df = pd.read_csv(path)
    df = df[df["회차"].notna()].copy()
    rows = []; no_sub = []        # no_sub: 기타 열인데 (세부인물) 표기가 없는 장면
    for _, r in df.iterrows():
        ep = int(r["회차"]); pending = []; used = set()
        for col in CHAR_COLS:
            cell = r.get(col)
            if pd.isna(cell): continue
            for part in str(cell).split("/"):
                part = norm(part)
                if not part: continue
                m = re.match(r"^(\d+)\s*[.,．]\s*(.*)$", part)   # 앞 숫자 + . 또는 ,
                if m: order, rest = int(m.group(1)), m.group(2).strip()
                else: order, rest = None, part
                sub = None
                if col == "기타":
                    mp = re.match(r"^\((.*?)\)\s*(.*)$", rest)     # (세부인물) 이름
                    if mp: sub, rest = norm(mp.group(1)), mp.group(2).strip()
                    else:  no_sub.append((ep, rest))
                rest = rest.rstrip(".").strip()                    # 끝 마침표 제거
                pending.append([order, col, sub, rest])
                if order is not None: used.add(order)
        nxt = (max(used) + 1) if used else 1              # 번호 누락 보정
        for it in pending:
            if it[0] is None: it[0] = nxt; nxt += 1
        for order, col, sub, rest in pending:
            rows.append(dict(회차=ep, 회차내순서=order, 초점화자=col,
                             세부인물=(sub if sub else (col if col!="기타" else "기타")),
                             장면이름=rest, 장면사건=strip_event(rest)))
    out = pd.DataFrame(rows).sort_values(["회차","회차내순서"]).reset_index(drop=True)
    out.insert(0, "전역순서", range(1, len(out)+1))
    out["장면번호"] = out["회차"].astype(str) + "-" + out["회차내순서"].astype(str)
    out.attrs["세부인물_누락"] = no_sub                # 검증용 (CSV에는 저장되지 않음)
    return out

def validate_scenes(sc):
    """원자료 입력 오류 점검. 문제가 없으면 '문제 0건'을 출력한다."""
    issues = []
    for ep, g in sc.groupby("회차"):
        s = sorted(g["회차내순서"])
        if s != list(range(1, len(s) + 1)):
            issues.append((ep, "순서번호 중복·공백", s))
    name = sc["장면이름"]
    checks = {
        "구분자 '/' 누락 의심": name.str.contains(r"\S\s+\d+\s*[.,．]\s*\S"),
        "번호가 두 번 붙음":    name.str.match(r"^\d+\s*[.,]"),
        "괄호 짝 오류":        name.str.count(r"\(") != name.str.count(r"\)"),
    }
    for label, mask in checks.items():
        for r in sc[mask].itertuples():
            issues.append((r.회차, label, f"{r.초점화자}: {r.장면이름}"))
    etc = sc[sc["초점화자"] == "기타"]
    bad_sub = etc["세부인물"].str.contains(r"[&·/]|불분명")   # 규칙: 두 명은 "A, B", 모르면 "기타"
    for r in etc[bad_sub].itertuples():
        issues.append((r.회차, "세부인물 표기 규칙 확인", f"({r.세부인물}) {r.장면이름}"))
    for ep, rest in sc.attrs.get("세부인물_누락", []):
        issues.append((ep, "기타 열 (세부인물) 누락", rest))
    print(f"[원자료 검증] 문제 {len(issues)}건")
    for it in sorted(issues, key=lambda x: x[0]):
        print("  ", *it)
    return issues

scenes = parse_scenes(RAW_CSV)
ISSUES = validate_scenes(scenes)
scenes.to_csv(SCENES_CSV, index=False, encoding="utf-8-sig")
print("정제 CSV 저장:", SCENES_CSV)
print(f"총 장면 {len(scenes)}개 · 회차 {scenes['회차'].nunique()}개")
print(scenes["초점화자"].value_counts().to_string())
print(scenes.head().to_string())


# ## 2. 분량 가중치 부여


scenes["회차장면수"] = scenes.groupby("회차")["전역순서"].transform("count")
scenes["장면가중치"] = 1.0 / scenes["회차장면수"]
print("가중치 총합(=유효 회차 수):", round(scenes["장면가중치"].sum(), 1))


# ## 3. 초점화자 빈도 원그래프 (균등 / 분량 가중)
#
# 주요 4인은 개별 조각으로, '기타'는 등장 20회 이상인 세부인물만 분리하고 나머지는 '기타(그 외)'로 묶는다.
# 세부인물이 두 명인 장면(`(A, B)`)은 비중을 두 사람에게 1/2씩 나누고, 20회 기준을 셀 때는 각자 1회로 센다.
# 세부인물을 `(기타)`로 적은 장면은 개별 조각으로 분리하지 않고 '기타(그 외)'에 넣는다.
# 분리되는 인물의 순서와 색은 등장 횟수 기준으로 한 번 정해 두 그래프가 같이 쓴다.
# 조각은 12시 방향부터 시계 방향으로 놓는다. 4% 이상인 조각은 비율을 조각 안에, 그보다 작은 조각은 이름과 비율을
# 바깥 라벨에 함께 적고, 라벨이 겹치지 않도록 세로 간격을 벌려 지시선으로 잇는다.


OTHER_MIN = 20
OTHER_COLORS = ["#eda100","#008300","#4a3aa7","#e34949","#6da7ec","#00a0b0"]

# '기타' 장면을 세부인물 단위로 펼친다. (A, B)처럼 두 명이면 각자 몫 1/2.
etc_long = scenes[scenes["초점화자"]=="기타"].copy()
etc_long["인물"] = etc_long["세부인물"].str.split(",").apply(lambda xs: [x.strip() for x in xs if x.strip()])
etc_long["몫"] = 1.0 / etc_long["인물"].str.len()
etc_long = etc_long.explode("인물")

# 분리 기준(20회)은 등장 횟수 그대로(장면마다 1회씩) 센다. 순서·색은 여기서 한 번만 정한다.
appear = etc_long["인물"].value_counts()
MAJOR_OTHERS = sorted([n for n, k in appear.items() if k >= OTHER_MIN and n != "기타"],
                      key=lambda n: (-appear[n], n))
OTHER_COLOR = {n: OTHER_COLORS[i % len(OTHER_COLORS)] for i, n in enumerate(MAJOR_OTHERS)}
print("기타에서 분리되는 인물(등장 횟수):", {n: int(appear[n]) for n in MAJOR_OTHERS})

def pie_data(weighted):
    w = scenes["장면가중치"] if weighted else pd.Series(1.0, index=scenes.index)
    labels, values, colors = [], [], []
    for name in ["나비에","하인리","소비에슈","라스타"]:
        labels.append(name); values.append(float(w[scenes["초점화자"]==name].sum()))
        colors.append(CHAR_COLOR[name])
    ew = etc_long["몫"] * (etc_long["장면가중치"] if weighted else 1.0)   # 2인 장면은 1/2씩
    ow = ew.groupby(etc_long["인물"]).sum()
    for n in MAJOR_OTHERS:
        labels.append(f"기타·{n}"); values.append(float(ow[n])); colors.append(OTHER_COLOR[n])
    rest = float(ow.drop(MAJOR_OTHERS).sum())
    if rest > 0: labels.append("기타(그 외)"); values.append(rest); colors.append("#c9c7c0")
    return labels, values, colors

SMALL_PCT = 4.0    # 이보다 작은 조각은 비율을 바깥 라벨에 함께 적는다
LABEL_GAP = 0.10   # 바깥 라벨 사이 최소 세로 간격(반지름=1 기준)

def spread(ys, gap, top=1.25):
    """세로 위치를 순서는 유지한 채 최소 간격 gap 이상으로 벌린다(위로 넘치면 아래로 되민다)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    y = [ys[i] for i in order]
    for k in range(1, len(y)):
        y[k] = max(y[k], y[k-1] + gap)
    if y and y[-1] > top:
        y[-1] = top
        for k in range(len(y) - 2, -1, -1):
            y[k] = min(y[k], y[k+1] - gap)
    out = [0.0] * len(ys)
    for k, i in enumerate(order): out[i] = y[k]
    return out

def draw_pie(ax, labels, values, colors, title):
    total = sum(values)
    pcts = [v / total * 100 for v in values]
    wedges, _ = ax.pie(values, colors=colors, startangle=90, counterclock=False,
                       wedgeprops={"linewidth": 1.5, "edgecolor": "white"})
    # 큰 조각: 비율을 조각 안에
    for w, p in zip(wedges, pcts):
        if p >= SMALL_PCT:
            a = np.deg2rad((w.theta1 + w.theta2) / 2)
            ax.text(0.72*np.cos(a), 0.72*np.sin(a), f"{p:.1f}%", ha="center", va="center", fontsize=9)
    # 바깥 라벨: 좌우로 나눠 세로 간격을 벌린 뒤 지시선으로 잇는다
    items = []
    for w, lab, p in zip(wedges, labels, pcts):
        a = np.deg2rad((w.theta1 + w.theta2) / 2)
        text = lab if p >= SMALL_PCT else f"{lab}  {p:.1f}%"
        items.append((a, text))
    for side in (1, -1):
        idx = [i for i, (a, _) in enumerate(items) if (np.cos(a) >= 0) == (side == 1)]
        if not idx: continue
        ys = spread([1.12*np.sin(items[i][0]) for i in idx], LABEL_GAP)
        for i, y in zip(idx, ys):
            a, text = items[i]
            x0, y0 = np.cos(a), np.sin(a)
            ax.annotate(text, xy=(x0, y0), xytext=(1.32*side, y),
                        ha="left" if side == 1 else "right", va="center", fontsize=9,
                        arrowprops=dict(arrowstyle="-", color="#9a9893", lw=0.7,
                                        shrinkA=0, shrinkB=2,
                                        connectionstyle=f"angle,angleA=0,angleB={np.rad2deg(a):.1f}"))
    ax.set_xlim(-1.9, 1.9); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)

fig, axs = plt.subplots(1, 2, figsize=(15, 6.4))
for ax, wtd, ttl in [(axs[0], False, "균등 (장면 1개=1)"), (axs[1], True, "분량 가중 (1/회차 장면수)")]:
    labels, values, colors = pie_data(wtd)
    draw_pie(ax, labels, values, colors, f"초점화자별 장면 비중 · {ttl}")
fig.tight_layout(); fig.savefig(f"{OUTDIR}/초점화자01_원그래프.png", dpi=130, bbox_inches="tight"); plt.close(fig); print("저장:", f"{OUTDIR}/초점화자01_원그래프.png")


# ## 4. 장면 진행에 따른 초점화자 변화 (시퀀스 스트립)
#
# 가로축은 장면 순서. 각 장면을 초점화자 색으로 칠한 띠다. 균등 버전은 장면마다 폭 1,
# 가중 버전은 폭 = 1/회차 장면수(→ 회차마다 총폭 1로 균일).


def strip_by_focalizer(weighted, fname, title):
    seg = scenes.sort_values("전역순서").reset_index(drop=True)
    widths = seg["장면가중치"].values if weighted else np.ones(len(seg))
    lefts  = np.concatenate([[0], np.cumsum(widths)[:-1]])
    colors = seg["초점화자"].map(CHAR_COLOR).values
    fig, ax = plt.subplots(figsize=(13, 1.9))
    ax.bar(lefts, height=1, width=widths, align="edge", color=colors, linewidth=0)
    ax.set_xlim(0, widths.sum()); ax.set_ylim(0, 1); ax.set_yticks([])
    ax.set_xlabel("회차 진행 (가중)" if weighted else "장면 순서"); ax.set_title(title, fontsize=12)
    # 범례
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=CHAR_COLOR[c], label=c) for c in CHAR_COLS],
              ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.35), fontsize=9, frameon=False)
    for s in ["top","right","left"]: ax.spines[s].set_visible(False)
    fig.savefig(f"{OUTDIR}/{fname}", dpi=140, bbox_inches="tight"); plt.close(fig); print("저장:", f"{OUTDIR}/{fname}")

strip_by_focalizer(False, "초점화자02_시퀀스_균등.png", "장면 진행에 따른 초점화자 · 균등 (색=인물)")
strip_by_focalizer(True,  "초점화자03_시퀀스_가중.png", "장면 진행에 따른 초점화자 · 분량 가중 (색=인물)")


# ## 5. 장면(사건) 기준 시퀀스 — 같은 이름=같은 색
#
# 번호를 뗀 장면 이름(`장면사건`)이 같으면, 중간에 다른 장면이 끼어 있어도 **전역적으로 같은 색**을
# 배정한다(첫 등장 순서대로 황금각 고유색). 전체 버전과 회차 구간 분할 버전을 만든다.


def build_scene_color_map(df):
    names = list(dict.fromkeys(df.sort_values("전역순서")["장면사건"]))  # 첫 등장 순 유일
    cols, h = {}, 0.11
    for i, nm in enumerate(names):
        h = (h + 0.6180339887) % 1.0                # 황금각 hue 회전
        s = 0.70 if i % 2 == 0 else 0.52
        v = 0.90 if i % 2 == 0 else 0.72
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        cols[nm] = f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
    return cols

SCENE_CMAP = build_scene_color_map(scenes)
print("고유 사건 수(색 개수):", len(SCENE_CMAP))

# 전체
seg = scenes.sort_values("전역순서").reset_index(drop=True)
colors = seg["장면사건"].map(SCENE_CMAP).values
fig, ax = plt.subplots(figsize=(13, 1.9))
ax.bar(np.arange(len(seg)), height=1, width=1, align="edge", color=colors, linewidth=0)
ax.set_xlim(0, len(seg)); ax.set_ylim(0, 1); ax.set_yticks([])
ax.set_xlabel("장면 순서"); ax.set_title("장면(사건) 기준 시퀀스 · 전체 (같은 이름=같은 색)", fontsize=12)
for s in ["top","right","left"]: ax.spines[s].set_visible(False)
fig.savefig(f"{OUTDIR}/초점화자04_장면시퀀스_전체.png", dpi=140, bbox_inches="tight"); plt.close(fig); print("저장:", f"{OUTDIR}/초점화자04_장면시퀀스_전체.png")


# 구간 분할 (회차 기준) — 전역 색 지도를 공유하므로 구간이 달라도 같은 사건은 같은 색
SPLIT = [(1,88),(89,200),(201,262),(263,337)]
fig, axs = plt.subplots(len(SPLIT), 1, figsize=(13, 7.2))
for ax, (a, b) in zip(axs, SPLIT):
    s = scenes[(scenes["회차"]>=a)&(scenes["회차"]<=b)].sort_values("전역순서").reset_index(drop=True)
    ax.bar(np.arange(len(s)), height=1, width=1, align="edge",
           color=s["장면사건"].map(SCENE_CMAP).values, linewidth=0)
    # 회차 경계(얇은 흰 선) → 회차별 장면 수만큼 길이 차이
    starts = s.groupby("회차").head(1).index[1:]          # 각 회차 첫 장면 위치
    for x in starts: ax.axvline(x, color="white", lw=0.6)
    ax.set_xlim(0, len(s)); ax.set_ylim(0, 1); ax.set_yticks([])
    ax.set_title(f"{a}–{b}화", loc="left", fontsize=10)
    for sp in ["top","right","left"]: ax.spines[sp].set_visible(False)
axs[-1].set_xlabel("구간 내 장면 순서")
fig.suptitle("장면(사건) 기준 시퀀스 · 구간 분할 (같은 이름=같은 색, 전 구간 공유)", fontsize=12, y=1.01)
fig.tight_layout(); fig.savefig(f"{OUTDIR}/초점화자05_장면시퀀스_분할.png", dpi=140, bbox_inches="tight"); plt.close(fig); print("저장:", f"{OUTDIR}/초점화자05_장면시퀀스_분할.png")


# ## 6. 서사 시기별 초점화자 비중 (분량 가중)
#
# 경계는 80·260화 기준 세 시기(1기 1–80 / 2기 81–260 / 3기 261–337). 각 시기에서 인물별
# 초점화 비중을 분량 가중으로 계산한다.


PERIODS = [("1기 (1–80화)",1,80), ("2기 (81–260화)",81,260), ("3기 (261–337화)",261,337)]

def weighted_share(period_a, period_b, focalizers):
    """한 시기에서 지정 초점화자(들)의 분량 가중 비중(%)."""
    seg = scenes[(scenes["회차"]>=period_a)&(scenes["회차"]<=period_b)]
    tot = seg["장면가중치"].sum()
    return seg[seg["초점화자"].isin(focalizers)]["장면가중치"].sum() / tot * 100

# 시기 × 초점화자 가중 비중 표
rows = []
for nm, a, b in PERIODS:
    rows.append({"시기": nm,
                 **{c: round(weighted_share(a, b, [c]), 1) for c in CHAR_COLS}})
share_tbl = pd.DataFrame(rows).set_index("시기")
print("[시기별 초점화자 분량 가중 비중 %]"); print(share_tbl.to_string())

# 그래프: 소비에슈·라스타·기타 3인 비교
fig, ax = plt.subplots(figsize=(9, 4.6))
labs = [p[0] for p in PERIODS]; x = np.arange(len(labs)); w = 0.25
for i, c in enumerate(["소비에슈","라스타","기타"]):
    vals = share_tbl[c].values
    bars = ax.bar(x + (i-1)*w, vals, w, color=CHAR_COLOR[c], label=c)
    ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylabel("초점화자 비율 (%)")
ax.set_title("시기별 초점화자 비율 · 분량 가중 (소비에슈·라스타·기타)")
ax.legend(); ax.grid(axis="y", color=GRID)
for s in ["top","right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUTDIR}/초점화자06_시기별비중.png", dpi=130, bbox_inches="tight"); plt.close(fig); print("저장:", f"{OUTDIR}/초점화자06_시기별비중.png")


# ## 7. 보고서용 인터랙티브 그래프·표 (HTML)
#
# 위에서 계산한 값으로 `보고서_구성요소_인터랙티브/` 아래에 초점화자 그래프 6개(plotly, 확대·이동·마우스오버)와
# 표 4개(HTML)를 만든다. 그래프 HTML에는 plotly 라이브러리가 들어 있어 인터넷 없이 열린다.
# plotly가 설치돼 있지 않으면 그래프는 건너뛰고 표만 만든다.


import html as _html
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    go = None
    print("[알림] plotly가 없어 인터랙티브 그래프는 건너뜁니다 (설치: pip install plotly). 표는 만듭니다.")

REPORT_DIR = os.path.join(BASE, "보고서_구성요소_인터랙티브")
GRAPH_DIR  = os.path.join(REPORT_DIR, "그래프_인터랙티브")
TABLE_DIR  = os.path.join(REPORT_DIR, "표_HTML")
for d in (GRAPH_DIR, TABLE_DIR): os.makedirs(d, exist_ok=True)

PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"], "responsive": True}
FONT = "Noto Sans CJK KR, system-ui, sans-serif"
seq = scenes.sort_values("전역순서").reset_index(drop=True)
SEQ_HOVER = "%{customdata[0]}화 %{customdata[1]}번째 장면<br>초점화자 %{customdata[2]}<br>%{customdata[3]}<extra></extra>"

def _base_layout(title, height, margin):
    return dict(title=dict(text=title, x=0.5, font=dict(size=17, color=INK)),
                font=dict(family=FONT, color=INK), margin=margin,
                paper_bgcolor="#fcfcfb", plot_bgcolor="#fcfcfb", height=height)

def _save_fig(fig, name, height):
    path = os.path.join(GRAPH_DIR, name)
    fig.write_html(path, include_plotlyjs=True, full_html=True, config=PLOTLY_CONFIG, default_height=f"{height}px")
    print("저장:", path)

def _who(r):
    """마우스오버용 초점화자 표기: 기타는 세부인물을 함께 적는다."""
    return f"기타({r['세부인물']})" if r["초점화자"] == "기타" else r["초점화자"]

def _custom(df_):
    return np.stack([df_["회차"].astype(str), df_["회차내순서"].astype(str),
                     df_.apply(_who, axis=1), df_["장면이름"].map(_html.escape)], axis=-1)

if go is not None:
    # 초점화자01 원그래프 (균등 / 분량 가중) — 작은 조각은 범례와 마우스오버로 확인
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "domain"}, {"type": "domain"}]],
                        subplot_titles=["균등 (장면 1개=1)", "분량 가중 (1/회차 장면수)"], horizontal_spacing=0.04)
    for col, wtd in [(1, False), (2, True)]:
        labels, values, colors = pie_data(wtd)
        tot = sum(values)
        text = [f"{v/tot*100:.1f}%" if v/tot*100 >= SMALL_PCT else "" for v in values]
        unit = "가중 합" if wtd else "장면"
        fig.add_trace(go.Pie(labels=labels, values=values, sort=False, direction="clockwise", rotation=0,
                             marker=dict(colors=colors, line=dict(color="white", width=1.5)),
                             text=text, textinfo="text", textposition="inside", insidetextorientation="horizontal",
                             hovertemplate=f"%{{label}}<br>{unit} %{{value:,.{2 if wtd else 1}f}}<br>%{{percent:.1%}}<extra></extra>",
                             name="분량 가중" if wtd else "균등", legendgroup="pie"), row=1, col=col)
    fig.update_layout(**_base_layout(f"초점화자별 장면 비중 (장면 {len(scenes):,}개 · 회차 {scenes['회차'].nunique()}개)",
                                     520, dict(t=90, b=40, l=20, r=20)),
                      legend=dict(orientation="v", x=1.0, y=0.5, font=dict(size=12)))
    _save_fig(fig, "초점화자01_원그래프.html", 520)

    # 초점화자02·03 시퀀스 스트립 (색=인물) — 인물별 trace라 범례로 켜고 끌 수 있다
    def plotly_strip(weighted, name, title):
        widths = seq["장면가중치"].values if weighted else np.ones(len(seq))
        lefts = np.concatenate([[0], np.cumsum(widths)[:-1]])
        fig = go.Figure()
        for ch in CHAR_COLS:
            m = (seq["초점화자"] == ch).values
            fig.add_trace(go.Bar(x=lefts[m] + widths[m]/2, y=np.ones(m.sum()), width=widths[m], name=ch,
                                 marker=dict(color=CHAR_COLOR[ch], line=dict(width=0)),
                                 customdata=_custom(seq[m]), hovertemplate=SEQ_HOVER))
        fig.update_layout(**_base_layout(title, 360, dict(t=96, b=40, l=30, r=28)), barmode="overlay", bargap=0,
                          xaxis=dict(showgrid=False, linecolor=GRID, range=[0, widths.sum()],
                                     title=dict(text="회차 진행 (회차마다 폭 1)" if weighted else "장면 순서"),
                                     rangeslider=dict(visible=True, thickness=0.12)),
                          yaxis=dict(visible=False, range=[0, 1]),
                          legend=dict(orientation="h", y=1.03, yanchor="bottom", x=0.5, xanchor="center"))
        _save_fig(fig, name, 360)

    plotly_strip(False, "초점화자02_시퀀스_균등.html", "장면 진행에 따른 초점화자 · 균등 (색=인물)")
    plotly_strip(True,  "초점화자03_시퀀스_가중.html", "장면 진행에 따른 초점화자 · 분량 가중 (색=인물)")

    # 초점화자04 장면(사건) 시퀀스 · 전체 (같은 이름=같은 색)
    EVENT_HOVER = ("%{customdata[0]}화 %{customdata[1]}번째 장면<br>초점화자 %{customdata[2]}<br>"
                   "%{customdata[3]}<br>사건: %{customdata[4]}<extra></extra>")
    def _event_custom(df_):
        return np.concatenate([_custom(df_), df_["장면사건"].map(_html.escape).values[:, None]], axis=1)

    fig = go.Figure(go.Bar(x=np.arange(len(seq)) + 0.5, y=np.ones(len(seq)), width=1,
                           marker=dict(color=seq["장면사건"].map(SCENE_CMAP).values, line=dict(width=0)),
                           customdata=_event_custom(seq), hovertemplate=EVENT_HOVER, showlegend=False))
    fig.update_layout(**_base_layout(f"장면(사건) 기준 시퀀스 · 전체 (같은 이름=같은 색, 사건 {len(SCENE_CMAP)}개)",
                                     320, dict(t=64, b=40, l=30, r=28)), bargap=0,
                      xaxis=dict(showgrid=False, linecolor=GRID, range=[0, len(seq)], title=dict(text="장면 순서"),
                                 rangeslider=dict(visible=True, thickness=0.12)),
                      yaxis=dict(visible=False, range=[0, 1]))
    _save_fig(fig, "초점화자04_장면시퀀스_전체.html", 320)

    # 초점화자05 장면(사건) 시퀀스 · 구간 분할 — 흰 세로선 = 회차 경계
    fig = make_subplots(rows=len(SPLIT), cols=1, vertical_spacing=0.09,
                        subplot_titles=[f"{a}–{b}화" for a, b in SPLIT])
    for row, (a, b) in enumerate(SPLIT, start=1):
        s = scenes[(scenes["회차"] >= a) & (scenes["회차"] <= b)].sort_values("전역순서").reset_index(drop=True)
        fig.add_trace(go.Bar(x=np.arange(len(s)) + 0.5, y=np.ones(len(s)), width=1,
                             marker=dict(color=s["장면사건"].map(SCENE_CMAP).values, line=dict(width=0)),
                             customdata=_event_custom(s), hovertemplate=EVENT_HOVER, showlegend=False), row=row, col=1)
        for x in s.groupby("회차").head(1).index[1:]:
            fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, line=dict(color="white", width=0.6),
                          row=row, col=1)
        fig.update_xaxes(range=[0, len(s)], showgrid=False, linecolor=GRID, row=row, col=1)
        fig.update_yaxes(visible=False, range=[0, 1], row=row, col=1)
    fig.update_xaxes(title_text="구간 내 장면 순서", row=len(SPLIT), col=1)
    fig.update_annotations(xanchor="left", x=0, font=dict(size=13))
    fig.update_layout(**_base_layout("장면(사건) 기준 시퀀스 · 구간 분할 (같은 이름=같은 색, 전 구간 공유)",
                                     640, dict(t=80, b=50, l=30, r=28)), bargap=0)
    _save_fig(fig, "초점화자05_장면시퀀스_분할.html", 640)

    # 초점화자06 시기별 비중 (분량 가중) — 나비에·하인리는 범례를 눌러 켠다
    fig = go.Figure()
    labs = list(share_tbl.index)
    for ch in CHAR_COLS:
        fig.add_trace(go.Bar(x=labs, y=share_tbl[ch].values, name=ch, marker_color=CHAR_COLOR[ch],
                             text=[f"{v:.1f}" for v in share_tbl[ch].values], textposition="outside",
                             visible=True if ch in ("소비에슈", "라스타", "기타") else "legendonly",
                             hovertemplate=f"%{{x}}<br>{ch} %{{y:.1f}}%<extra></extra>"))
    fig.update_layout(**_base_layout("시기별 초점화자 비율 · 분량 가중 (나비에·하인리는 범례를 눌러 표시)", 480,
                                     dict(t=80, b=54, l=64, r=28)), barmode="group",
                      xaxis=dict(showgrid=False, linecolor=GRID),
                      yaxis=dict(gridcolor=GRID, title=dict(text="초점화자 비율 (%)")),
                      legend=dict(orientation="h", y=1.08, x=0))
    _save_fig(fig, "초점화자06_시기별비중.html", 480)

# ── 표 (HTML) ───────────────────────────────────────────────────
TABLE_CSS = """:root{--ink:#0b0b0b;--sub:#52514e;--muted:#898781;--line:#e6e5df;--surface:#fcfcfb;--blue:#2a78d6;--green:#1baf7a;--red:#e34948}
*{box-sizing:border-box}
body{margin:0;background:#f4f3ef;color:var(--ink);font-family:'Noto Sans CJK KR',system-ui,sans-serif;line-height:1.7}
.wrap{max-width:1040px;margin:0 auto;padding:32px 24px 60px}
h1{font-size:20px;margin:0 0 4px} .meta{color:var(--muted);font-size:12.5px;margin-bottom:20px}
img{width:100%;border:1px solid var(--line);border-radius:10px;background:#fff}
table{border-collapse:collapse;width:100%;margin:6px 0;font-size:14px;background:var(--surface)}
th,td{border:1px solid var(--line);padding:7px 11px;text-align:left}
th{background:#efeee9;font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.barcell{width:290px} .bar{display:inline-block;height:12px;background:var(--blue);border-radius:3px}
.cards{display:flex;flex-wrap:wrap;gap:12px;margin:6px 0}
.card{flex:1;min-width:120px;background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .k{font-size:12px;color:var(--muted)} .card .v{font-size:22px;font-weight:700;margin-top:3px}
.two{display:flex;gap:20px;flex-wrap:wrap}.two>div{flex:1;min-width:280px}
.small{font-size:13px;color:var(--sub)} h3{font-size:14px;color:var(--sub);margin:14px 0 6px}
.tag{display:inline-block;background:var(--red);color:#fff;border-radius:5px;padding:1px 7px;font-size:12px}
.tag.g{background:var(--green)}
.dot{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:baseline}
"""
E = _html.escape
META = f"재혼 황후 초점화자 분석 · 장면 {len(scenes):,}개 · 회차 {scenes['회차'].nunique()}개"

def _save_table(name, title, body):
    page = (f"<!doctype html><html lang='ko'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{E(title)}</title>"
            f"<style>\n{TABLE_CSS}</style></head><body><div class='wrap'><h1>{E(title)}</h1>"
            f"<div class='meta'>{E(META)}</div>{body}</div></body></html>")
    path = os.path.join(TABLE_DIR, name)
    with open(path, "w", encoding="utf-8") as f: f.write(page)
    print("저장:", path)

def _table(headers, rows, num_cols=()):
    th = "".join(f"<th class='num'>{h}</th>" if i in num_cols else f"<th>{h}</th>" for i, h in enumerate(headers))   # 머리글은 호출하는 쪽에서 이스케이프
    tr = "".join("<tr>" + "".join(f"<td class='num'>{v}</td>" if i in num_cols else f"<td>{v}</td>"
                                  for i, v in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"

dot = lambda col: f"<span class='dot' style='background:{col}'></span>"

# 초점화자표01 요약
cards = [("장면 수", f"{len(scenes):,}"), ("회차 수", f"{scenes['회차'].nunique()}"),
         ("회차당 평균 장면", f"{len(scenes)/scenes['회차'].nunique():.2f}"), ("고유 사건 수", f"{len(SCENE_CMAP)}"),
         ("원자료 검증", f"문제 {len(ISSUES)}건")]
_save_table("초점화자표01_요약.html", "표 · 초점화자 분석 요약",
            "<div class='cards'>" + "".join(f"<div class='card'><div class='k'>{E(k)}</div><div class='v'>{E(v)}</div></div>"
                                            for k, v in cards) + "</div>"
            "<p class='small'>분량 가중치 = 1 / (그 회차의 장면 수). 회차마다 합이 1이므로 가중 합계는 회차 수와 같다.</p>")

# 초점화자표02 초점화자별 장면 수·비율
cnt = scenes["초점화자"].value_counts().reindex(CHAR_COLS)
wsum = scenes.groupby("초점화자")["장면가중치"].sum().reindex(CHAR_COLS)
rows2 = [(dot(CHAR_COLOR[ch]) + E(ch), f"{int(cnt[ch]):,}", f"{cnt[ch]/cnt.sum()*100:.1f}%",
          f"{wsum[ch]:.2f}", f"{wsum[ch]/wsum.sum()*100:.1f}%") for ch in CHAR_COLS]
rows2.append(("<b>합계</b>", f"<b>{int(cnt.sum()):,}</b>", "<b>100.0%</b>", f"<b>{wsum.sum():.2f}</b>", "<b>100.0%</b>"))
_save_table("초점화자표02_초점화자별_장면수.html", "표 · 초점화자별 장면 수와 비율",
            _table(["초점화자", "장면 수", "비율(균등)", "가중 합", "비율(분량 가중)"], rows2, (1, 2, 3, 4)))

# 초점화자표03 기타 세부인물
ew_u = etc_long.groupby("인물")["몫"].sum()
ew_w = (etc_long["몫"] * etc_long["장면가중치"]).groupby(etc_long["인물"]).sum()
SUB_MIN = 5
order = sorted(appear.index, key=lambda n: (-appear[n], n))
shown = [n for n in order if appear[n] >= SUB_MIN]
rows3 = [((dot(OTHER_COLOR[n]) if n in OTHER_COLOR else "") + E(n), int(appear[n]), f"{ew_u[n]:.1f}",
          f"{ew_w[n]:.2f}", "따로 표시" if n in MAJOR_OTHERS else "기타(그 외)") for n in shown]
rest = [n for n in order if appear[n] < SUB_MIN]
rows3.append((f"그 외 {len(rest)}명(각 {SUB_MIN}회 미만)", int(appear[rest].sum()), f"{ew_u[rest].sum():.1f}",
              f"{ew_w[rest].sum():.2f}", "기타(그 외)"))
multi = etc_long[etc_long["몫"] < 1].drop_duplicates("전역순서")
_save_table("초점화자표03_기타_세부인물.html", "표 · 기타 초점화자의 세부인물",
            f"<p class='small'>등장 횟수는 장면마다 1회로 센다(원그래프 분리 기준 {OTHER_MIN}회). "
            f"세부인물이 두 명인 장면 {len(multi)}개는 균등·가중 몫을 두 사람에게 1/2씩 나눴다. "
            f"'기타'는 세부인물을 특정할 수 없는 장면이다.</p>"
            + _table(["세부인물", "등장 횟수", "균등 몫", "가중 몫", "원그래프"], rows3, (1, 2, 3)))

# 초점화자표04 시기별 비중 (분량 가중)
rows4 = [(E(p),) + tuple(f"{share_tbl.loc[p, ch]:.1f}" for ch in CHAR_COLS) for p in share_tbl.index]
_save_table("초점화자표04_시기별_비중.html", "표 · 서사 시기별 초점화자 비중(분량 가중, %)",
            "<p class='small'>각 시기 안에서 장면 가중치(1/회차 장면수)를 초점화자별로 합해 비율로 나타냈다.</p>"
            + _table(["시기"] + [f"{dot(CHAR_COLOR[ch])}{E(ch)}" for ch in CHAR_COLS], rows4, (1, 2, 3, 4, 5)))
