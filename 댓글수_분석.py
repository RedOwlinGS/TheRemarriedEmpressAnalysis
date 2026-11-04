# -*- coding: utf-8 -*-
"""재혼 황후 · 회차별 댓글수 분석 (재현 코드)

실행:  python 댓글수_분석.py
입력:  data/재혼황후_회차별_원자료.csv
출력:  outputs/그래프01~06_*.png, 보고서_구성요소_인터랙티브/(그래프 HTML 6개·표 HTML 8개), 표와 통계는 화면에 출력
"""


# # 재혼 황후 · 회차별 댓글수 분석 (재현 코드)
#
# 이 스크립트는 논문의 「회차별 댓글수」 분석에 사용한 모든 자료(정제 CSV·그래프·구간 분류·이상치·추이 기반 시기 구분)를 처음부터 재현한다.
#
# **분석 순서**
# 1. 데이터 로드 및 정제
# 2. 기술통계
# 3. 추이 그래프 (막대 · 꺾은선)
# 4. 댓글수 구간 분류 (5구간)
# 5. IQR 이상치 정의 및 제외 후 재분류
# 6. 전체 최대·최소 및 국소(±10화, 1부·2부 안에서) 이상치
# 7. 변화점 탐지(PELT · 동적계획법)에 의한 추이 기반 6단계 시기 구분 (이상치 포함/제외)
# 8. 시기 × 댓글수 구간 교차표
# 9. 이상치 포함/제외 두 버전의 일치도 확인
# 10. 보고서용 인터랙티브 그래프·표(HTML) 생성
#
# **의존 라이브러리**: `pandas`, `numpy`, `matplotlib`, `scipy`, `ruptures`, `plotly`(인터랙티브 그래프)
# (설치: `pip install pandas numpy matplotlib scipy ruptures plotly` — requirements.txt 참고)
#
# **데이터**: `data/재혼황후_회차별_원자료.csv` 하나만 사용한다. 이 원자료는
# `회차 · 제목 · 일자 · 나비에 · 하인리 · 소비에슈 · 라스타 · 기타 · 댓글수(…)` 열로 구성되며,
# 이 분석은 `회차` 와 `댓글수(…)` 열만 읽는다.
# 댓글수 집계 시점은 2026-08-27 기준이며, 326–337화는 약 34개월 휴재 후 2023-01-24에 재개된 2부 회차이다.


# 의존 라이브러리 설치(처음 한 번):  pip install -r requirements.txt


import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")             # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.stats import pearsonr, spearmanr
import ruptures as rpt
import os

# ── 한글 폰트 설정 (OS별 자동 탐색) ──────────────────────────────
def set_korean_font():
    candidates = ["Malgun Gothic", "AppleGothic", "Apple SD Gothic Neo",
                  "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR",
                  "Noto Sans CJK JP", "UnDotum", "Gulim"]
    available = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in available:
            plt.rcParams["font.family"] = c
            print(f"한글 폰트 사용: {c}")
            break
    else:
        print("[경고] 한글 폰트를 찾지 못했습니다. NanumGothic 등을 설치하세요 "
              "(예: Linux `apt install fonts-nanum`). 한글이 □로 보일 수 있습니다.")
    plt.rcParams["axes.unicode_minus"] = False
set_korean_font()


# ── 설정 ────────────────────────────────────────────────────────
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

# 색상 (dataviz 검증 팔레트 기반)
BLUE, GREEN, GRAY, RED = "#2a78d6", "#1baf7a", "#898781", "#e34948"
INK, SUB, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


# ── 데이터 로드 (원자료 CSV에서 회차 + 댓글수만 추출) ───────────
raw  = pd.read_csv(RAW_CSV)
ccol = [c for c in raw.columns if str(c).startswith("댓글수")][0]   # '댓글수(260827)'
df   = raw[["회차", ccol]].dropna(subset=["회차"]).copy()
df.columns = ["회차", "댓글수"]
df["회차"] = df["회차"].astype(int); df["댓글수"] = df["댓글수"].astype(int)
df = df.sort_values("회차").reset_index(drop=True)

c = df["댓글수"].values.astype(float)
N = len(df)
print(f"총 {N}개 회차, 댓글수 {int(c.min())}~{int(c.max())}")
print(df.head().to_string())


# ## 2. 기술통계
#
# 표준편차는 표본표준편차(분모 n−1)이다.


desc = dict(n=N, 평균=c.mean(), 중앙값=float(np.median(c)), 표준편차=c.std(ddof=1),
            최소=int(c.min()), 최대=int(c.max()),
            Q1=float(np.percentile(c,25)), Q3=float(np.percentile(c,75)))
for k,v in desc.items():
    print(f"{k:>5}: {v:,.1f}" if isinstance(v,float) else f"{k:>5}: {v}")


# ## 3. 추이 그래프 (막대 · 꺾은선)


q1, q3 = np.percentile(c, [25, 75]); IQR = q3 - q1
HI = q3 + 1.5 * IQR          # IQR 상단 경계 (이상치 기준)
median = float(np.median(c))

# 막대그래프
fig, ax = plt.subplots(figsize=(13, 4.2))
ax.bar(df["회차"], df["댓글수"], width=1.0, color=BLUE)
ax.axhline(HI, color=RED, lw=1, ls="--", label=f"IQR 상단 경계 {HI:.0f}")
ax.axhline(median, color=GRAY, lw=1, ls=":", label=f"중앙값 {median:.0f}")
ax.set_xlabel("회차"); ax.set_ylabel("댓글수"); ax.set_xlim(0, N + 1)
ax.set_title("회차별 댓글수 · 막대그래프"); ax.legend(); ax.grid(axis="y", color=GRID)
for s in ["top","right"]: ax.spines[s].set_visible(False)
fig.savefig(f"{OUTDIR}/그래프01_막대그래프.png", dpi=130, bbox_inches="tight"); plt.close(fig); print("저장:", f"{OUTDIR}/그래프01_막대그래프.png")

# 꺾은선그래프 (+ 11화 이동평균)
fig, ax = plt.subplots(figsize=(13, 4.2))
ax.plot(df["회차"], df["댓글수"], color=BLUE, lw=1.2, label="댓글수")
ax.plot(df["회차"], df["댓글수"].rolling(11, center=True, min_periods=1).mean(),
        color=RED, lw=1.8, label="11화 이동평균")
ax.set_xlabel("회차"); ax.set_ylabel("댓글수"); ax.set_xlim(0, N + 1)
ax.set_title("회차별 댓글수 · 꺾은선그래프"); ax.legend(); ax.grid(color=GRID)
for s in ["top","right"]: ax.spines[s].set_visible(False)
fig.savefig(f"{OUTDIR}/그래프02_꺾은선그래프.png", dpi=130, bbox_inches="tight"); plt.close(fig); print("저장:", f"{OUTDIR}/그래프02_꺾은선그래프.png")


# ## 4. 댓글수 구간 분류 (5구간)
#
# 해석이 쉬운 고정 임계값(200 · 500 · 1,000 · 2,000)으로 다섯 구간으로 나눈다.


BIN_EDGES = [0, 200, 500, 1000, 2000, np.inf]
BIN_NAMES = ["매우 낮음 (<200)", "낮음 (200–499)", "보통 (500–999)",
             "높음 (1000–1999)", "매우 높음 (≥2000)"]
df["구간"] = pd.cut(df["댓글수"], bins=BIN_EDGES, labels=BIN_NAMES, right=False)
bin_counts = df["구간"].value_counts().reindex(BIN_NAMES)
print(bin_counts.to_string())


# ## 5. IQR 이상치 정의 및 제외 후 재분류


df["이상치"] = df["댓글수"] > HI
n_out = int(df["이상치"].sum())
LO = q1 - 1.5 * IQR          # IQR 하단 경계
n_low = int((df["댓글수"] < LO).sum())
print(f"IQR 상단 경계 {HI:.0f} 초과 → 상단 이상치 {n_out}개 / 하단 경계 {LO:.0f} 미만 → 하단 이상치 {n_low}개")
print("제외 회차:", sorted(df.loc[df['이상치'], '회차'].tolist()))

keep = df[~df["이상치"]].copy()
EDGES2 = [0, 200, 500, 1000, int(HI) + 1]
NAMES2 = ["매우 낮음 (<200)", "낮음 (200–499)", "보통 (500–999)", f"높음 (1000–{int(HI)})"]
keep["구간2"] = pd.cut(keep["댓글수"], bins=EDGES2, labels=NAMES2, right=False)
bin_counts2 = keep["구간2"].value_counts().reindex(NAMES2)
print(); print(bin_counts2.to_string())

# 전체 vs 이상치 제외 분류 비교 그래프
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, data, ttl, col in [(axs[0], bin_counts, "전체 337회차", BLUE),
                           (axs[1], bin_counts2, f"이상치 {n_out}개 제외", GREEN)]:
    ax.bar(range(len(data)), data.values, color=col)
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(data.index, rotation=20, ha="right", fontsize=8)
    ax.set_title(ttl); ax.grid(axis="y", color=GRID)
    for i, v in enumerate(data.values): ax.text(i, v+1, int(v), ha="center", fontsize=9)
    for s in ["top","right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUTDIR}/그래프03_구간분류_비교.png", dpi=130, bbox_inches="tight"); plt.close(fig); print("저장:", f"{OUTDIR}/그래프03_구간분류_비교.png")


# ## 6. 전체 최대·최소 및 국소(±10화) 이상치
#
# 각 회차를 **앞뒤 10화(자기 제외, 최대 20개)의 중앙값**과 비교해, 배율이 2.0배 이상이면 국소 급등,
# 0.5배 이하이면 국소 급락으로 분류한다. 주변 흐름 대비 튀는 회차를 포착하기 위한 기준이다.
# 325화와 326화 사이에는 약 34개월 휴재가 있으므로, 주변 창은 같은 부(1부 1–325화 / 2부 326–337화) 안에서만 잡는다.


print("전체 최대 5:", df.nlargest(5, "댓글수")[["회차","댓글수"]].values.tolist())
print("전체 최소 5:", df.nsmallest(5, "댓글수")[["회차","댓글수"]].values.tolist())

PART2_START = 326                       # 휴재 후 재개 회차 (2부 시작)
is_part2 = df["회차"] >= PART2_START
rows = []
for _, r in df.iterrows():
    e, v = r["회차"], r["댓글수"]
    same_part = is_part2 == (e >= PART2_START)
    win = df[same_part & (df["회차"] >= e-10) & (df["회차"] <= e+10) & (df["회차"] != e)]["댓글수"]
    med = win.median()
    rows.append((e, v, med, v/med if med > 0 else np.nan))
local = pd.DataFrame(rows, columns=["회차","댓글수","국소중앙값","배율"])
spikes = local[local["배율"] >= 2.0].sort_values("배율", ascending=False)
dips   = local[local["배율"] <= 0.5].sort_values("배율")
print(f"\n국소 급등(≥2.0×) {len(spikes)}개 / 국소 급락(≤0.5×) {len(dips)}개")
print("\n[국소 급등 상위 10]"); print(spikes.head(10).to_string(index=False))
print("\n[국소 급락 상위 10]"); print(dips.head(10).to_string(index=False))


# ## 7. 변화점 탐지에 의한 추이 기반 시기 구분
#
# 회차 순서로 배열한 댓글수를, 각 구간을 그 구간 평균으로 근사할 때의 제곱오차 합(ℓ₂ 비용, "평균 이동")이
# 최소가 되도록 몇 개의 등질 구간으로 분할한다(Killick et al., 2012; Truong et al., 2020). `ruptures`의 두 알고리즘을 쓴다.
#
# - **동적계획법(Dynp)** — 구간 수를 K=6으로 고정하고 전역 최적 분할을 구한다(최소 구간 12화).
# - **PELT** — 구간 수를 정하지 않고 변화점 하나마다 벌점 σ²·ln n(BIC형)을 매긴다. σ는 1차 차분의
#   MAD로 추정한 잡음 표준편차다(최소 구간 12화). 두 방법은 같은 비용을 최소화하므로, PELT가 6구간을 내면 Dynp K=6과 같다.
#
# 이상치 포함/제외 데이터에 두 방법을 각각 적용한다. BIC형 벌점의 PELT는 6구간보다 잘게 나눈다
# (이상치 포함 14구간, 제외 15구간). 최종 6단계는 K=6 동적계획법 결과와 해석을 바탕으로 연구자가 정했고,
# 아래 대조표는 각 최종 경계를 어떤 탐지 결과가 지지하는지(±5회차) 보여 준다. 최종 경계 다섯 개는 모두
# PELT(이상치 포함) 변화점에 들어 있으며, 325/326 경계는 약 34개월 휴재(2020-03-31 → 2023-01-24) 시점과도 일치한다.


def detect_boundaries(signal, ep_array, n_stages=6, min_size=12):
    """동적계획법으로 정확히 n_stages개 구간이 되도록 변화점을 탐지, 각 구간의 끝 회차를 반환."""
    algo = rpt.Dynp(model="l2", min_size=min_size, jump=1).fit(signal.astype(float))
    bkps = algo.predict(n_bkps=n_stages - 1)
    return [int(ep_array[i-1]) for i in bkps[:-1]]

ep = df["회차"].values
# 이상치 포함본 / 제외본에서 각각 독립 탐지 (K=6)
b_incl = detect_boundaries(df["댓글수"].values, ep)
keep_s = df[~df["이상치"]].reset_index(drop=True)
b_excl = detect_boundaries(keep_s["댓글수"].values, keep_s["회차"].values)
print("독립 탐지 경계(각 구간 끝 회차, K=6)")
print("  이상치 포함:", b_incl)
print("  이상치 제외:", b_excl)
print("  → 두 결과가 공통으로 잡는 경계:",
      sorted({i for i in b_incl for j in b_excl if abs(i-j) <= 5}))


def detect_pelt(signal, ep_array, min_size=12):
    """PELT(ℓ₂)로 변화점 탐지. 벌점 = σ²·ln n (BIC형), σ = 1차 차분 MAD 기반 잡음 추정치. 각 구간의 끝 회차를 반환."""
    x = signal.astype(float)
    d = np.diff(x)
    sigma = np.median(np.abs(d - np.median(d))) / 0.6745 / np.sqrt(2)
    pen = sigma**2 * np.log(len(x))
    bkps = rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(x).predict(pen=pen)
    return [int(ep_array[i-1]) for i in bkps[:-1]], pen

p_incl, pen_incl = detect_pelt(df["댓글수"].values, ep)
p_excl, pen_excl = detect_pelt(keep_s["댓글수"].values, keep_s["회차"].values)
print("PELT 탐지 경계(각 구간 끝 회차, BIC형 벌점)")
print(f"  이상치 포함 (벌점 {pen_incl:.3g}, {len(p_incl)+1}구간):", p_incl)
print(f"  이상치 제외 (벌점 {pen_excl:.3g}, {len(p_excl)+1}구간):", p_excl)


# ── 최종 채택 6단계 ──
# K=6 동적계획법 결과와 해석을 바탕으로 정한 경계. 지지하는 탐지 결과(±5회차)는 아래 대조표 참고:
# 64: Dynp·PELT 포함본 / 121: Dynp 포함본·PELT 양쪽 / 214: 네 결과 모두 / 262: Dynp 제외본·PELT 양쪽 / 325: PELT 양쪽 + 휴재 시점
STAGES = [(1,64,"1. 도입기"), (65,121,"2. 정점기"), (122,214,"3. 고조 유지기"),
          (215,262,"4. 하락기"), (263,325,"5. 저조기"), (326,337,"6. 2부(휴재 후 재개)")]

def stage_of(e):
    for a,b,nm in STAGES:
        if a <= e <= b: return nm
df["시기"] = df["회차"].apply(stage_of)

# 시기별 통계 (이상치 포함/제외)
rows=[]
for a,b,nm in STAGES:
    s = df[(df["회차"]>=a)&(df["회차"]<=b)]; sc = s[~s["이상치"]]
    rows.append((nm, f"{a}–{b}", len(s), int(s["이상치"].sum()),
                 round(s["댓글수"].mean(),1), round(s["댓글수"].median(),1),
                 round(sc["댓글수"].mean(),1), round(sc["댓글수"].median(),1)))
stage_stats = pd.DataFrame(rows, columns=["시기","회차","n","이상치",
                           "평균(포함)","중앙값(포함)","평균(제외)","중앙값(제외)"])
print(stage_stats.to_string())


# ── 최종 경계가 어느 탐지 결과에서 확인되는지 (±5회차 이내 가장 가까운 경계, 없으면 —) ──
FINAL_B = [b for _, b, _ in STAGES[:-1]]
def nearest(b, found, tol=5):
    hits = [x for x in found if abs(x - b) <= tol]
    return min(hits, key=lambda x: abs(x - b)) if hits else "—"
boundary_check = pd.DataFrame({
    "최종 경계(구간 끝 회차)": FINAL_B,
    "Dynp 포함": [nearest(b, b_incl) for b in FINAL_B],
    "Dynp 제외": [nearest(b, b_excl) for b in FINAL_B],
    "PELT 포함": [nearest(b, p_incl) for b in FINAL_B],
    "PELT 제외": [nearest(b, p_excl) for b in FINAL_B],
})
print(boundary_check.to_string())


# ── 시기 구분 그래프 (이상치 포함 / 제외) ──
BAND = ["#e8f0fb","#fdf1e0","#eaf6f0","#f3eef8","#f0eae4","#fbe9ee"]
def plot_segmented(exclude, ymax, fname, title):
    yy = df["댓글수"].values.astype(float).copy()
    if exclude: yy = np.where(df["이상치"].values, np.nan, yy)
    roll = pd.Series(yy).rolling(7, center=True, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(13, 4.6))
    for i,(a,b,nm) in enumerate(STAGES):
        ax.axvspan(a-0.5, b+0.5, color=BAND[i], zorder=0)
        sub = df[(df["회차"]>=a)&(df["회차"]<=b)]
        m = (sub[~sub["이상치"]] if exclude else sub)["댓글수"].mean()
        ax.hlines(m, a, b, color=RED, lw=2.4, zorder=3)
        if i>0: ax.axvline(a-0.5, color="#666", lw=1, ls="--")
        ax.annotate(f"{nm}\n{a}–{b}화\n평균 {m:.0f}", xy=((a+b)/2, ymax*0.97),
                    ha="center", va="top", fontsize=8, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.85))
    ax.plot(ep, yy, color="#9aabbb", lw=0.8, alpha=0.7, zorder=1)
    ax.plot(ep, roll, color=BLUE, lw=1.4, zorder=2, label="7화 이동평균")
    ax.set_title(title); ax.set_xlabel("회차"); ax.set_ylabel("댓글수")
    ax.set_xlim(0, 340); ax.set_ylim(0, ymax); ax.grid(axis="y", color=GRID)
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    fig.savefig(f"{OUTDIR}/{fname}", dpi=130, bbox_inches="tight"); plt.close(fig); print("저장:", f"{OUTDIR}/{fname}")

plot_segmented(False, 7200, "그래프04_6단계_이상치포함.png",
               "추이 기반 6단계 시기 구분 · 이상치 포함 (붉은선=구간 평균)")
plot_segmented(True, 2400, "그래프05_6단계_이상치제외.png",
               f"추이 기반 6단계 시기 구분 · 이상치 제외 (상단 {n_out}개 제외)")


# ## 8. 시기 × 댓글수 구간 교차표


cross = pd.crosstab(df["시기"], df["구간"]).reindex([nm for _,_,nm in STAGES])[BIN_NAMES]
print("[회차 수]"); print(cross.to_string())
print("\n[행 비율 %]"); print((cross.div(cross.sum(axis=1), axis=0)*100).round(1).to_string())

# 누적 막대 (회차 수 / 100% 비율)
BCOL = ["#c9c7c0","#9ec5f4","#2a78d6","#eda100","#e34948"]
short = [nm.split(". ")[1] for _,_,nm in STAGES]
pct = cross.div(cross.sum(axis=1), axis=0)*100
fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
for data, ax, ttl, ylab in [(cross,axs[0],"시기별 구간 구성 (회차 수)","회차 수"),
                            (pct,axs[1],"시기별 구간 비율 (100%)","비율 (%)")]:
    bottom = np.zeros(len(short))
    for i, l in enumerate(BIN_NAMES):
        ax.bar(short, data[l].values, bottom=bottom, color=BCOL[i], label=l); bottom += data[l].values
    ax.set_title(ttl); ax.set_ylabel(ylab)
    ax.tick_params(axis="x", labelrotation=18)
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID)
axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUTDIR}/그래프06_시기별_구간분포.png", dpi=130, bbox_inches="tight"); plt.close(fig); print("저장:", f"{OUTDIR}/그래프06_시기별_구간분포.png")


# ## 9. 이상치 포함/제외 두 버전의 일치도 확인 (기술적)
#
# 같은 6구간에서 산출한 구간 평균이 두 조건에서 얼마나 같은 경향을 보이는지 확인한다.
# 같은 경계를 쓰는 6개 값(n=6)의 비교이므로 독립적인 검증이라기보다, 이상치를 빼도 구간 평균의
# 대소 순서가 유지되는지 보는 기술적 확인이다.
# (논문에는 시각적으로 명료한 이상치 제외 버전을 싣고, 이 지표는 두 버전의 경향이 같다는 보조 설명으로만 쓴다.)


inc = stage_stats["평균(포함)"].values
exc = stage_stats["평균(제외)"].values
print(f"Pearson  r   = {pearsonr(inc, exc)[0]:.4f}")
print(f"Spearman rho = {spearmanr(inc, exc)[0]:.4f}  (구간 평균 대소 순위 일치도)")
print("평균이 큰 순서의 시기 번호(포함):", [int(i)+1 for i in np.argsort(-inc)])
print("평균이 큰 순서의 시기 번호(제외):", [int(i)+1 for i in np.argsort(-exc)])
print("\n두 독립 탐지가 공통으로 잡는 구조적 경계(±5회차):",
      sorted({i for i in b_incl for j in b_excl if abs(i-j) <= 5}),
      "→ 최대 하락 지점(214/215)이 이상치와 무관하게 재현됨")


# ## 10. 보고서용 인터랙티브 그래프·표 (HTML)
#
# 위에서 계산한 값으로 `보고서_구성요소_인터랙티브/` 아래에 그래프 6개(plotly, 확대·이동·마우스오버)와
# 표 8개(HTML)를 만든다. 그래프 HTML에는 plotly 라이브러리가 들어 있어 인터넷 없이 열린다.
# plotly가 설치돼 있지 않으면 그래프는 건너뛰고 표만 만든다.


import html as _html
import re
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

_m = re.search(r"(\d{2})(\d{2})(\d{2})", ccol)                 # '댓글수(260827)' → '26.08.27'
SNAP = ".".join(_m.groups()) if _m else ""
STAGE_RANGES = [(a, b) for a, b, _ in STAGES]

# ── 그래프 (plotly) ──────────────────────────────────────────────
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"], "responsive": True}
FONT = "Noto Sans CJK KR, system-ui, sans-serif"

def _base_layout(title, height, margin):
    return dict(title=dict(text=title, x=0.5, font=dict(size=17, color=INK)),
                font=dict(family=FONT, color=INK), margin=margin,
                paper_bgcolor="#fcfcfb", plot_bgcolor="#fcfcfb", height=height)

def _save_fig(fig, name, height):
    path = os.path.join(GRAPH_DIR, name)
    fig.write_html(path, include_plotlyjs=True, full_html=True, config=PLOTLY_CONFIG, default_height=f"{height}px")
    print("저장:", path)

if go is not None:
    TS = dict(showgrid=False, linecolor=GRID, rangeslider=dict(visible=True, thickness=0.07), title=dict(text="회차"))
    M1 = dict(t=64, b=54, l=64, r=28)

    # 그래프01 막대
    fig = go.Figure(go.Bar(x=ep, y=c, name="댓글수", marker_color=BLUE,
                           hovertemplate="%{x}화<br>댓글수 %{y:,}<extra></extra>"))
    for yv, color, dash, text, ya in [(HI, RED, "dash", f"IQR 상단 {HI:.0f}", "bottom"),
                                      (median, GRAY, "dot", f"중앙값 {median:.0f}", "top")]:
        fig.add_shape(type="line", x0=0, x1=1, xref="x domain", y0=yv, y1=yv, yref="y",
                      line=dict(color=color, dash=dash, width=1))
        fig.add_annotation(x=1, xref="x domain", xanchor="right", y=yv, yref="y", yanchor=ya,
                           showarrow=False, text=text)
    fig.update_layout(**_base_layout(f"회차별 댓글수 · 막대그래프 (집계 {SNAP})", 460, M1), hovermode="x unified",
                      xaxis=TS, yaxis=dict(gridcolor=GRID, title=dict(text="댓글수")))
    _save_fig(fig, "그래프01_막대그래프.html", 460)

    # 그래프02 꺾은선 + 11화 이동평균
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ep, y=c, mode="lines", name="댓글수", line=dict(color=BLUE, width=1.2),
                             hovertemplate="%{x}화<br>댓글수 %{y:,}<extra></extra>"))
    fig.add_trace(go.Scatter(x=ep, y=df["댓글수"].rolling(11, center=True, min_periods=1).mean(), mode="lines",
                             name="11화 이동평균", line=dict(color=RED, width=2),
                             hovertemplate="%{x}화<br>이동평균 %{y:.0f}<extra></extra>"))
    fig.update_layout(**_base_layout(f"회차별 댓글수 · 꺾은선그래프 (집계 {SNAP})", 460, M1), hovermode="x unified",
                      xaxis=TS, yaxis=dict(gridcolor=GRID, title=dict(text="댓글수")))
    _save_fig(fig, "그래프02_꺾은선그래프.html", 460)

    # 그래프03 구간 분류 비교
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.10,
                        subplot_titles=[f"전체 {N}회차", f"이상치 제외 후 (경계 {HI:.0f})"])
    for col, data, name, color in [(1, bin_counts, "전체", BLUE), (2, bin_counts2, "제외", GREEN)]:
        fig.add_trace(go.Bar(x=list(data.index), y=[int(v) for v in data.values], name=name, marker_color=color,
                             text=[str(int(v)) for v in data.values], textposition="outside",
                             hovertemplate="%{x}<br>%{y}개<extra></extra>"), row=1, col=col)
        fig.update_xaxes(tickangle=25, showgrid=False, row=1, col=col)
        fig.update_yaxes(gridcolor=GRID, title_text="회차 수", row=1, col=col)
    fig.update_layout(**_base_layout("댓글수 구간 분류 · 전체 vs 이상치 제외", 480, dict(t=80, b=90, l=50, r=28)),
                      showlegend=False)
    _save_fig(fig, "그래프03_구간분류_비교.html", 480)

    # 그래프04·05 6단계 시기 구분
    def plotly_segmented(exclude, ymax, name, title):
        yy = df["댓글수"].values.astype(float).copy()
        if exclude: yy = np.where(df["이상치"].values, np.nan, yy)
        roll = pd.Series(yy).rolling(7, center=True, min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ep, y=yy, mode="lines", connectgaps=False,
                                 name="댓글수 (이상치 제외)" if exclude else "댓글수",
                                 line=dict(color="#9aabbb", width=0.8),
                                 hovertemplate="%{x}화<br>댓글수 %{y:,}<extra></extra>"))
        fig.add_trace(go.Scatter(x=ep, y=roll, mode="lines", name="7화 이동평균", line=dict(color=BLUE, width=1.5),
                                 hovertemplate="%{x}화<br>이동평균 %{y:.0f}<extra></extra>"))
        for i, (a, b, nm) in enumerate(STAGES):
            sub = df[(df["회차"] >= a) & (df["회차"] <= b)]
            m = (sub[~sub["이상치"]] if exclude else sub)["댓글수"].mean()
            fig.add_shape(type="rect", x0=a-0.5, x1=b+0.5, y0=0, y1=1, xref="x", yref="y domain",
                          fillcolor=BAND[i], opacity=1, layer="below", line_width=0)
            fig.add_shape(type="line", x0=a, x1=b, y0=m, y1=m, line=dict(color=RED, width=2.5), layer="above")
            if i > 0:
                fig.add_shape(type="line", x0=a-0.5, x1=a-0.5, y0=0, y1=1, xref="x", yref="y domain",
                              line=dict(color="#666", dash="dash", width=1))
            fig.add_annotation(x=(a+b)/2, y=ymax*0.97, yanchor="top", showarrow=False, align="center",
                               text=f"<b>{nm}</b><br>{a}–{b}화<br>평균 {m:.0f}",
                               bgcolor="rgba(255,255,255,0.82)", bordercolor="#ccc", borderwidth=1,
                               font=dict(size=10, color=INK))
        fig.update_layout(**_base_layout(title, 500, M1), hovermode="x unified",
                          xaxis=dict(showgrid=False, linecolor=GRID, title=dict(text="회차"), range=[0, 340]),
                          yaxis=dict(gridcolor=GRID, title=dict(text="댓글수"), range=[0, ymax]),
                          legend=dict(orientation="h", y=1.02, x=0))
        _save_fig(fig, name, 500)

    plotly_segmented(False, 7200, "그래프04_6단계_이상치포함.html",
                     "추이 기반 6단계 시기 구분 · 이상치 포함 (붉은선=구간 평균)")
    plotly_segmented(True, 2400, "그래프05_6단계_이상치제외.html",
                     f"추이 기반 6단계 시기 구분 · 이상치 제외 (상단 {n_out}개 제외)")

    # 그래프06 시기 × 구간 분포 (누적 막대: 회차 수 / 100%)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.10, subplot_titles=["회차 수", "비율 (100% 기준)"])
    for i, l in enumerate(BIN_NAMES):
        lab = l.replace(" (", "(")
        fig.add_trace(go.Bar(x=short, y=[int(v) for v in cross[l].values], name=lab, legendgroup=lab,
                             marker_color=BCOL[i], hovertemplate=f"%{{x}}<br>{lab} %{{y}}개<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Bar(x=short, y=[round(float(v), 1) for v in pct[l].values], name=lab, legendgroup=lab,
                             showlegend=False, marker_color=BCOL[i],
                             hovertemplate=f"%{{x}}<br>{lab} %{{y:.1f}}%<extra></extra>"), row=1, col=2)
    for col in (1, 2):
        fig.update_xaxes(tickangle=18, showgrid=False, row=1, col=col)
        fig.update_yaxes(gridcolor=GRID, row=1, col=col)
    fig.update_layout(**_base_layout("시기 × 댓글수 구간 분포", 500, dict(t=80, b=80, l=50, r=28)),
                      barmode="stack", legend=dict(orientation="h", y=-0.18, x=0))
    _save_fig(fig, "그래프06_시기별_구간분포.html", 500)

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
"""
E = _html.escape

def _save_table(name, title, body):
    page = (f"<!doctype html><html lang='ko'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{E(title)}</title>"
            f"<style>\n{TABLE_CSS}</style></head><body><div class='wrap'><h1>{E(title)}</h1>"
            f"<div class='meta'>재혼 황후 댓글수 분석 · 집계 {SNAP}</div>{body}</div></body></html>")
    path = os.path.join(TABLE_DIR, name)
    with open(path, "w", encoding="utf-8") as f: f.write(page)
    print("저장:", path)

def _table(headers, rows, num_cols=()):
    th = "".join(f"<th class='num'>{E(h)}</th>" if i in num_cols else f"<th>{E(h)}</th>" for i, h in enumerate(headers))
    tr = "".join("<tr>" + "".join(f"<td class='num'>{v}</td>" if i in num_cols else f"<td>{v}</td>"
                                  for i, v in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"

def _bin_rows(counts):
    tot = counts.sum()
    return [(E(k), int(v), f"{v/tot*100:.1f}%",
             f"<span class='bar' style='width:{v/tot*260:.1f}px'></span>") for k, v in counts.items()]

def _bin_table(counts):
    t = _table(["구간", "회차 수", "비율", "분포"], _bin_rows(counts), num_cols=(1, 2))
    return t.replace("<td><span class='bar'", "<td class='barcell'><span class='bar'")

# 표01 요약 통계
cards = [("회차 수", f"{N}"), ("평균 댓글수", f"{c.mean():.0f}"), ("중앙값", f"{np.median(c):.0f}"),
         ("최소 ~ 최대", f"{int(c.min()):,} ~ {int(c.max()):,}"), ("표준편차(표본)", f"{c.std(ddof=1):.0f}"),
         ("사분위(Q1~Q3)", f"{q1:.0f}~{q3:.0f}")]
_save_table("표01_요약통계.html", "표 · 요약 통계",
            "<div class='cards'>" + "".join(f"<div class='card'><div class='k'>{E(k)}</div><div class='v'>{E(v)}</div></div>"
                                            for k, v in cards) + "</div>")
# 표02·03 구간 분류
_save_table("표02_댓글수구간분류_전체.html", f"표 · 댓글수 구간 분류(전체 {N}회차)", _bin_table(bin_counts))
_save_table("표03_이상치제외_재분류.html", "표 · 이상치 제외 후 재분류",
            f"<p class='small'>IQR 상단 경계 Q3+1.5×IQR = <b>{HI:.0f}</b> 초과 {n_out}개 회차 제외.</p>" + _bin_table(bin_counts2))
# 표04 전체 최대·최소
def _ep_rows(d, cols):
    return [tuple(f"{int(r['회차'])}화" if k == "회차" else (f"{int(r[k]):,}" if k == "댓글수" else
                  (f"{r[k]:.0f}" if k == "국소중앙값" else f"<b>{r[k]:.2f}×</b>")) for k in cols)
            for _, r in d.iterrows()]
two = lambda l, r: f"<div class='two'><div>{l}</div><div>{r}</div></div>"
_save_table("표04_전체최대최소.html", "표 · 전체 최대·최소 댓글수", two(
    "<h3><span class='tag'>최대 5</span></h3>" + _table(["회차", "댓글수"], _ep_rows(df.nlargest(5, "댓글수"), ["회차", "댓글수"]), (0, 1)),
    "<h3><span class='tag g'>최소 5</span></h3>" + _table(["회차", "댓글수"], _ep_rows(df.nsmallest(5, "댓글수"), ["회차", "댓글수"]), (0, 1))))
# 표05 국소 이상치
LC = ["회차", "댓글수", "국소중앙값", "배율"]
_save_table("표05_국소이상치_급등급락.html", "표 · 국소 이상치(앞뒤 10화 대비, 1부·2부 따로, 상위 12)",
            f"<p class='small'>각 회차를 같은 부(1부 1–{PART2_START-1}화 / 2부 {PART2_START}–{N}화) 안의 앞뒤 10화 중앙값과 비교했다. "
            f"국소 급등 {len(spikes)}개, 국소 급락 {len(dips)}개.</p>" + two(
    "<h3><span class='tag'>국소 급등 ≥2.0×</span></h3>" + _table(LC, _ep_rows(spikes.head(12), LC), (0, 1, 2, 3)),
    "<h3><span class='tag g'>국소 급락 ≤0.5×</span></h3>" + _table(LC, _ep_rows(dips.head(12), LC), (0, 1, 2, 3))))
# 표06 6단계 시기 통계
rows6 = [(E(r["시기"]), f"{r['회차']}화", int(r["n"]), f"{r['평균(포함)']:.0f}", f"{r['중앙값(포함)']:.0f}",
          f"{r['평균(제외)']:.0f}", int(r["이상치"])) for _, r in stage_stats.iterrows()]
_save_table("표06_6단계_시기통계.html", "표 · 추이 기반 6단계 시기 통계",
            _table(["시기", "회차", "회차 수", "평균(전체)", "중앙값", "평균(제외)", "이상치"], rows6, (1, 2, 3, 4, 5, 6)))
# 표07 시기 × 구간 교차표
rows7 = [(E(nm),) + tuple(int(v) for v in cross.loc[nm].values) + (f"<b>{int(cross.loc[nm].sum())}</b>",)
         for _, _, nm in STAGES]
_save_table("표07_시기x댓글수구간_교차표.html", "표 · 시기 × 댓글수 구간 교차표(회차 수)",
            _table(["시기"] + [b.replace(" (", "(") for b in BIN_NAMES] + ["합계"], rows7, tuple(range(1, 7))))
# 표08 변화점 경계 대조표
rows8 = [tuple(f"{v}화" if isinstance(v, (int, np.integer)) else E(str(v)) for v in r) for r in boundary_check.itertuples(index=False)]
_save_table("표08_변화점_경계대조표.html", "표 · 변화점 탐지 경계 대조표",
            "<p class='small'>최종 6단계 경계(각 구간의 끝 회차)마다, 네 가지 탐지 결과에서 ±5회차 안에 있는 가장 가까운 경계를 적었다(없으면 —). "
            f"Dynp는 구간 수 K=6 고정, PELT는 BIC형 벌점(이상치 포함 {pen_incl:,.0f}로 {len(p_incl)+1}구간, "
            f"이상치 제외 {pen_excl:,.0f}로 {len(p_excl)+1}구간)이다.</p>"
            + _table(list(boundary_check.columns), rows8, tuple(range(5))))


# ---
# ### 인용
# - Killick, R., Fearnhead, P., & Eckley, I. A. (2012). Optimal detection of changepoints with a linear computational cost. *Journal of the American Statistical Association, 107*(500), 1590–1598.
# - Truong, C., Oudre, L., & Vayatis, N. (2020). Selective review of offline change point detection methods. *Signal Processing, 167*, 107299.
