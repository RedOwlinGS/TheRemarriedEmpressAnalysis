# -*- coding: utf-8 -*-
"""재혼 황후 · 초점화자(focalizer) 분석 (재현 코드)

실행:  python 초점화자_분석.py
입력:  data/재혼황후_회차별_원자료.csv
출력:  data/장면_초점화자_정제.csv, outputs/초점화자01~06_*.png, 표는 화면에 출력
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
validate_scenes(scenes)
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
