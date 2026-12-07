import base64
from html import escape as html_escape
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd

ASSETS = Path(__file__).parent / "assets"
LOGO_WORDMARK = ASSETS / "logo_wordmark.png"
LOGO_EMBLEM = ASSETS / "logo_emblem.png"

st.set_page_config(
    page_title="Buffalo Burger DSS",
    page_icon=str(LOGO_EMBLEM),
    layout="wide"
)

# =====================================================================
# Constants
# =====================================================================

CRITERIA = ["Cost", "Location", "Performance", "Time", "Risk"]

CRITERIA_COLUMNS = [
    "Cost (EGP)",
    "Location Score",
    "Expected Customers",
    "Setup Time (Days)",
    "Competition Risk"
]

CRITERIA_TYPES = ["Cost", "Benefit", "Benefit", "Cost", "Cost"]
IS_BENEFIT = np.array([t == "Benefit" for t in CRITERIA_TYPES])

# Saaty's Random Index for n criteria
RANDOM_INDEX = {
    1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49
}

# Default pairwise comparison values (row criterion vs column criterion)
DEFAULT_PAIRS = [
    ("Cost", "Location", 2),
    ("Cost", "Performance", 3),
    ("Cost", "Time", 3),
    ("Cost", "Risk", 5),
    ("Location", "Performance", 2),
    ("Location", "Time", 2),
    ("Location", "Risk", 3),
    ("Performance", "Time", 2),
    ("Performance", "Risk", 3),
    ("Time", "Risk", 2)
]

DEFAULT_ALTERNATIVES = pd.DataFrame({
    "Location": ["Smouha", "Sidi Gaber", "Miami", "San Stefano", "Louran"],
    "Cost (EGP)": [120000, 100000, 85000, 150000, 90000],
    "Location Score": [8, 7, 6, 9, 7],
    "Expected Customers": [320, 280, 240, 350, 260],
    "Setup Time (Days)": [45, 35, 30, 60, 40],
    "Competition Risk": [7, 6, 8, 5, 4]
})

DEFAULT_PROBLEM = (
    "Buffalo Burger wants to open a new branch in Alexandria. "
    "Several districts are available, and each one differs in rent, "
    "accessibility, expected customer traffic, preparation time and "
    "competition. Management needs to choose the single best location."
)

# =====================================================================
# Session state (committed inputs; updated only when "Calculate" is pressed)
# =====================================================================

def empty_alternatives(names=None):
    """Alternatives table with names but no data, for the user to fill in."""
    if names is None:
        names = DEFAULT_ALTERNATIVES["Location"].tolist()
    df = pd.DataFrame({"Location": list(names)})
    for column in CRITERIA_COLUMNS:
        df[column] = np.nan
    return df


def init_state():
    ss = st.session_state
    if "company_name" not in ss:
        ss["company_name"] = "Buffalo Burger"
    if "problem_statement" not in ss:
        ss["problem_statement"] = DEFAULT_PROBLEM
    if "locations_data" not in ss:
        ss["locations_data"] = empty_alternatives()
    if "pairwise_values" not in ss:
        ss["pairwise_values"] = [float("nan")] * len(DEFAULT_PAIRS)
    if "editor_version" not in ss:
        # Changing widget keys discards stale edits after Auto fill / Clear / Undo
        ss["editor_version"] = 0
    if "undo_stack" not in ss:
        ss["undo_stack"] = []


init_state()


# =====================================================================
# Undo history
# =====================================================================

UNDO_KEYS = ["company_name", "problem_statement", "locations_data", "pairwise_values"]
MAX_UNDO = 50


def snapshot():
    ss = st.session_state
    return {
        "company_name": ss["company_name"],
        "problem_statement": ss["problem_statement"],
        "locations_data": ss["locations_data"].copy(),
        "pairwise_values": list(ss["pairwise_values"])
    }


def commit(**changes):
    """Save new inputs, remembering the previous ones so they can be undone."""
    ss = st.session_state
    before = snapshot()
    changed = False
    for key, value in changes.items():
        old = ss[key]
        if isinstance(value, pd.DataFrame):
            same = old.reset_index(drop=True).equals(value.reset_index(drop=True))
        elif isinstance(value, list):
            same = len(old) == len(value) and np.array_equal(
                np.array(old, dtype=float), np.array(value, dtype=float), equal_nan=True
            )
        else:
            same = old == value
        if not same:
            changed = True
        ss[key] = value
    if changed:
        ss["undo_stack"].append(before)
        del ss["undo_stack"][:-MAX_UNDO]


def undo():
    ss = st.session_state
    if not ss["undo_stack"]:
        return
    previous = ss["undo_stack"].pop()
    for key in UNDO_KEYS:
        ss[key] = previous[key]
    ss["editor_version"] += 1
    ss["show_undo_toast"] = True


# =====================================================================
# Calculation functions
# =====================================================================

def get_decision_matrix(df):
    """Return the numeric decision matrix, or None if any cell is invalid."""
    numeric = df[CRITERIA_COLUMNS].apply(pd.to_numeric, errors="coerce")
    X = numeric.to_numpy(dtype=float)
    if not np.isfinite(X).all() or (X <= 0).any():
        return None
    return X


def build_pairwise_matrix(values):
    n = len(CRITERIA)
    matrix = np.ones((n, n))
    for (a, b, _), value in zip(DEFAULT_PAIRS, values):
        i, j = CRITERIA.index(a), CRITERIA.index(b)
        matrix[i, j] = value
        matrix[j, i] = 1 / value
    return matrix


def ahp_criteria_weights(matrix):
    """AHP weights using the column-normalisation / row-average method."""
    n = matrix.shape[0]
    column_sums = matrix.sum(axis=0)
    normalized = matrix / column_sums
    weights = normalized.mean(axis=1)

    weighted_sum = matrix @ weights
    consistency_vector = weighted_sum / weights
    lambda_max = consistency_vector.mean()
    ci = (lambda_max - n) / (n - 1)
    ri = RANDOM_INDEX[n]
    cr = ci / ri if ri else 0.0

    return {
        "column_sums": column_sums,
        "normalized": normalized,
        "weights": weights,
        "weighted_sum": weighted_sum,
        "consistency_vector": consistency_vector,
        "lambda_max": lambda_max,
        "ci": ci,
        "ri": ri,
        "cr": cr
    }


def ahp_eigenvector_weights(matrix):
    """Exact AHP weights from the principal eigenvector (used for verification)."""
    values, vectors = np.linalg.eig(matrix)
    k = int(np.argmax(values.real))
    vector = np.abs(vectors[:, k].real)
    return vector / vector.sum(), float(values[k].real)


def decision_matrix_normalize(X):
    """
    Decision Matrix normalisation: each column becomes shares that sum to 1.
    Benefit criterion: s = x / sum(x)
    Cost criterion:    s = (1/x) / sum(1/x)
    """
    local = np.empty_like(X, dtype=float)
    for j in range(X.shape[1]):
        column = X[:, j]
        if IS_BENEFIT[j]:
            local[:, j] = column / column.sum()
        else:
            inverse = 1 / column
            local[:, j] = inverse / inverse.sum()
    return local


def topsis(X, weights):
    norms = np.sqrt((X ** 2).sum(axis=0))
    normalized = X / norms
    weighted = normalized * weights

    ideal_best = np.where(IS_BENEFIT, weighted.max(axis=0), weighted.min(axis=0))
    ideal_worst = np.where(IS_BENEFIT, weighted.min(axis=0), weighted.max(axis=0))

    s_plus = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
    s_minus = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))

    denominator = s_plus + s_minus
    closeness = np.divide(
        s_minus, denominator,
        out=np.zeros_like(s_minus),
        where=denominator != 0
    )

    return {
        "norms": norms,
        "normalized": normalized,
        "weighted": weighted,
        "ideal_best": ideal_best,
        "ideal_worst": ideal_worst,
        "s_plus": s_plus,
        "s_minus": s_minus,
        "closeness": closeness
    }


def rank_desc(values):
    return pd.Series(values).rank(method="min", ascending=False).astype(int).to_numpy()


def pairwise_complete(values):
    values = np.array(values, dtype=float)
    return bool(np.isfinite(values).all() and (values >= 1 / 9 - 1e-9).all() and (values <= 9).all())


def compute_ahp_weights():
    """Criteria weights from the pairwise comparisons. None until every comparison is filled in."""
    if not pairwise_complete(st.session_state["pairwise_values"]):
        return None
    pair_matrix = build_pairwise_matrix(st.session_state["pairwise_values"])
    ahp = ahp_criteria_weights(pair_matrix)
    return {
        "pair_matrix": pair_matrix,
        "ahp": ahp,
        "weights": ahp["weights"]
    }


def run_analysis(ahp_part):
    """Run the Decision Matrix and TOPSIS on the committed inputs. Returns None if data are invalid."""
    if ahp_part is None:
        return None
    df = st.session_state["locations_data"].reset_index(drop=True)
    X = get_decision_matrix(df)
    if X is None:
        return None

    names = df["Location"].astype(str).tolist()
    pair_matrix = ahp_part["pair_matrix"]
    ahp = ahp_part["ahp"]
    weights = ahp_part["weights"]

    dm_norm = decision_matrix_normalize(X)
    dm_scores = dm_norm @ weights

    tp = topsis(X, weights)

    dm_rank = rank_desc(dm_scores)
    topsis_rank = rank_desc(tp["closeness"])
    average_rank = (dm_rank + topsis_rank) / 2

    summary = pd.DataFrame({
        "Alternative": names,
        "Decision Matrix Score": dm_scores,
        "Decision Matrix Rank": dm_rank,
        "TOPSIS Closeness": tp["closeness"],
        "TOPSIS Rank": topsis_rank,
        "Average Rank": average_rank
    })
    # Final order: best average rank, ties broken by TOPSIS closeness
    summary = summary.sort_values(
        ["Average Rank", "TOPSIS Closeness"],
        ascending=[True, False]
    ).reset_index(drop=True)
    summary.insert(0, "Final Rank", np.arange(1, len(summary) + 1))

    return {
        "df": df,
        "X": X,
        "names": names,
        "pair_matrix": pair_matrix,
        "ahp": ahp,
        "weights": weights,
        "dm_norm": dm_norm,
        "dm_scores": dm_scores,
        "dm_rank": dm_rank,
        "topsis": tp,
        "topsis_rank": topsis_rank,
        "summary": summary
    }


def format_value(column, value):
    if column == "Cost (EGP)":
        return f"{value:,.0f} EGP"
    if column == "Setup Time (Days)":
        return f"{value:g} days"
    if column == "Expected Customers":
        return f"{value:g} customers/day"
    return f"{value:g}/10"


def criterion_positions(X, idx):
    """Position (1 = best) of alternative idx on every criterion."""
    positions = []
    for j in range(X.shape[1]):
        column = X[:, j]
        if IS_BENEFIT[j]:
            better = (column > column[idx]).sum()
        else:
            better = (column < column[idx]).sum()
        positions.append(int(better) + 1)
    return positions


def tidy_numbers(df):
    """Show whole-number columns as integers when they have no empty cells."""
    df = df.copy()
    for column in CRITERIA_COLUMNS:
        values = pd.to_numeric(df[column], errors="coerce")
        if values.notna().all() and (values % 1 == 0).all():
            df[column] = values.astype("int64")
        else:
            df[column] = values.astype(float)
    return df


def with_unsaved_edits(df, editor_key):
    """Apply edits typed in the data editor that were not saved with Save yet."""
    df = df.reset_index(drop=True).copy()
    state = st.session_state.get(editor_key)
    if isinstance(state, dict):
        for row, changes in state.get("edited_rows", {}).items():
            for column, value in changes.items():
                if column in df.columns:
                    if column in CRITERIA_COLUMNS:
                        df[column] = df[column].astype(float)
                    df.at[int(row), column] = value
    return df


def autofill_empty_cells(df):
    """
    Fill only the empty cells of rows whose name matches an example location.
    Other rows are kept exactly as they are. Returns (new_df, cells_filled).
    """
    df = df.reset_index(drop=True).copy()
    for column in CRITERIA_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    examples = {
        str(row["Location"]).strip().lower(): row
        for _, row in DEFAULT_ALTERNATIVES.iterrows()
    }
    filled = 0
    for i, name in enumerate(df["Location"]):
        example = examples.get(str(name).strip().lower())
        if example is None:
            continue
        for column in CRITERIA_COLUMNS:
            if pd.isna(df.at[i, column]):
                df.at[i, column] = float(example[column])
                filled += 1
    return tidy_numbers(df), filled


def pairwise_with_unsaved_edits(values, editor_key):
    """Apply comparison values typed in the editor that were not saved yet."""
    values = [float(v) for v in values]
    state = st.session_state.get(editor_key)
    if isinstance(state, dict):
        for row, changes in state.get("edited_rows", {}).items():
            if "Importance" in changes:
                new_value = changes["Importance"]
                values[int(row)] = float("nan") if new_value is None else float(new_value)
    return values


def autofill_pairwise(values):
    """Fill only the empty comparisons with the example values."""
    filled = 0
    new_values = list(values)
    for i, (_, _, example) in enumerate(DEFAULT_PAIRS):
        if not np.isfinite(new_values[i]):
            new_values[i] = float(example)
            filled += 1
    return new_values, filled


def data_is_empty():
    numeric = st.session_state["locations_data"][CRITERIA_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    return bool(numeric.isna().all().all())


def show_invalid_data_error():
    if AHP_PART is None:
        st.info(
            "The priorities are not set yet. Go to step 3, **Set your priorities**, "
            "fill in every comparison (or press **Auto fill**) and press **Calculate**."
        )
    if get_decision_matrix(st.session_state["locations_data"]) is not None:
        return
    if data_is_empty():
        st.info(
            "No data entered yet. Go to step 2, **Enter the data**, type in the data "
            "for each alternative and press **Save**, or press "
            "**Auto fill** to load the example data."
        )
    else:
        st.error(
            "The alternatives data contain empty, zero or negative values. "
            "Go to step 2, **Enter the data**, and enter positive numbers for every "
            "criterion, then press **Save**."
        )


AHP_PART = compute_ahp_weights()
RESULTS = run_analysis(AHP_PART)


# =====================================================================
# Style (Midnight Red) and layout helpers
# =====================================================================

ACCENT = "#e5232b"

# (page id, title, subtitle) for the four main steps
STEPS = [
    ("A. Problem Definition", "Define the problem", "Company and locations"),
    ("B. Data Input (Alternatives)", "Enter the data", "Rent, customers, risk…"),
    ("C1. AHP Analysis", "Set your priorities", "What matters most (AHP)"),
    ("D. Final Recommendation", "See the results", "Ranking and recommendation"),
]
STEP_PAGES = [s[0] for s in STEPS]

# (page id, label, icon) for the reference pages
LEARN_PAGES = [
    ("Decision Criteria", "The five criteria", ":material/checklist:"),
    ("Selected Techniques", "The techniques used", ":material/lightbulb:"),
    ("AHP Details", "How AHP works", ":material/balance:"),
    ("Decision Matrix", "How Decision Matrix ranks", ":material/table_chart:"),
    ("C2. TOPSIS Analysis", "How TOPSIS ranks", ":material/calculate:"),
    ("Techniques Comparison", "Compare the two methods", ":material/compare_arrows:"),
    ("Limitations and Conclusion", "Limitations and conclusion", ":material/flag:"),
]

if "page" not in st.session_state:
    st.session_state["page"] = "Company Overview"


def go_to(target):
    st.session_state["page"] = target


def step_done(index):
    if index == 0:
        return "A. Problem Definition" in st.session_state.get("visited", set())
    if index == 1:
        return RESULTS is not None
    if index == 2:
        return AHP_PART is not None and bool(st.session_state.get("ahp_calculated", False))
    return False


st.html(f"""
<style>
  [data-testid="stAppDeployButton"] {{ display: none; }}
  [data-testid="stMainBlockContainer"] {{ max-width: 1180px; padding-top: 3.6rem; }}
  [data-testid="stHeader"] {{ background: transparent; }}
  .st-key-undo_button {{ display: none !important; }}
  .stApp, [data-testid="stSidebar"] {{
    --dss-muted: color-mix(in srgb, currentColor 62%, transparent);
    --dss-faint: color-mix(in srgb, currentColor 45%, transparent);
    --dss-soft: color-mix(in srgb, currentColor 80%, transparent);
    --dss-line: color-mix(in srgb, currentColor 13%, transparent);
    --dss-surface: color-mix(in srgb, currentColor 4%, transparent);
    --dss-track: color-mix(in srgb, currentColor 12%, transparent);
    --dss-hover: color-mix(in srgb, currentColor 6%, transparent);
    --dss-accent-text: color-mix(in srgb, #e5232b 78%, currentColor);
    --dss-shadow: 0 6px 20px rgba(0,0,0,.14);
  }}

  /* Cards */
  [class*="st-key-card"] {{ background: var(--dss-surface); box-shadow: var(--dss-shadow); }}

  /* Buttons */
  [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {{
    box-shadow: 0 0 16px rgba(229,35,43,.28); font-weight: 700; }}

  /* Page header */
  .dss-top {{ display: flex; align-items: center; gap: 14px; font-size: 13px;
             color: var(--dss-muted); margin: 0 0 22px; }}
  .dss-progress {{ flex: 1; height: 6px; background: var(--dss-track); border-radius: 999px; overflow: hidden; }}
  .dss-progress div {{ height: 100%; background: {ACCENT}; border-radius: 999px; }}
  .dss-eyebrow {{ color: {ACCENT}; font-weight: 700; font-size: 13px; letter-spacing: .07em;
                 text-transform: uppercase; margin: 0; }}
  .dss-h1 {{ font-size: 2.1rem; font-weight: 800; margin: 4px 0 6px; line-height: 1.2; }}
  .dss-lead {{ color: var(--dss-muted); margin: 0 0 6px; max-width: 75ch; font-size: 1rem; }}
  .dss-tip {{ background: rgba(229,35,43,.08); border: 1px solid rgba(229,35,43,.3);
             border-radius: 12px; padding: 12px 16px; font-size: .95rem; }}

  /* Sidebar */
  [data-testid="stSidebar"] [data-testid="stElementToolbar"] {{ display: none; }}
  .dss-brand-sub {{ color: var(--dss-muted); font-size: 12.5px; margin: -6px 0 4px 2px; }}
  .dss-label {{ text-transform: uppercase; letter-spacing: .08em; font-size: 11px; font-weight: 700;
               color: var(--dss-muted); margin: 14px 0 2px 6px; }}
  [class*="st-key-navgroup"] button {{ justify-content: flex-start; background: transparent;
      border: none; box-shadow: none; padding: .5rem .75rem; min-height: 2.5rem; color: inherit; }}
  [class*="st-key-navgroup"] button:hover {{ background: var(--dss-hover); color: inherit; }}
  [class*="st-key-navgroup"] button > div {{ justify-content: flex-start; }}
  [class*="st-key-navgroup"] button p {{ font-weight: 600; font-size: .93rem; }}
  [class*="st-key-navgroup"] [data-testid="stIconMaterial"] {{ color: var(--dss-faint); }}
  .st-key-navgroup_learn button p {{ font-weight: 500; color: var(--dss-soft); }}
  [class*="st-key-navgroup"] [data-testid="stVerticalBlock"] {{ gap: 2px; }}

  /* Result cards */
  .dss-card {{ background: var(--dss-surface); border: 1px solid var(--dss-line); border-radius: 14px;
              padding: 20px 22px; box-shadow: var(--dss-shadow); height: 100%; }}
  .dss-card h3 {{ font-size: 1.1rem; margin: 0; }}
  .dss-card .sub {{ color: var(--dss-muted); font-size: .85rem; margin: 2px 0 6px; }}
  .dss-winner {{ background: radial-gradient(120% 140% at 0% 0%, rgba(229,35,43,.28), transparent 60%), var(--dss-surface); }}
  .dss-winner .lbl {{ font-size: 13px; font-weight: 700; color: var(--dss-muted); text-transform: uppercase;
                     letter-spacing: .06em; }}
  .dss-winner .name {{ font-size: 2.4rem; font-weight: 800; margin: 2px 0 8px; line-height: 1.1; }}
  .dss-badge {{ display: inline-block; background: rgba(229,35,43,.16); color: var(--dss-accent-text); font-weight: 600;
               font-size: 13px; padding: 4px 10px; border-radius: 999px; }}
  .dss-why {{ margin: 14px 0 0; padding-left: 18px; font-size: .95rem; }}
  .dss-why li {{ margin: 3px 0; }}
  .dss-stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 18px; }}
  .dss-stat {{ border: 1px solid var(--dss-line); border-radius: 10px; padding: 10px 12px; background: var(--dss-surface); }}
  .dss-stat b {{ display: block; font-size: 1.3rem; }}
  .dss-stat span {{ font-size: 12px; color: var(--dss-muted); }}
  .dss-rank {{ display: grid; grid-template-columns: 36px minmax(90px, 160px) 1fr 64px; align-items: center;
              gap: 12px; padding: 9px 0; border-bottom: 1px solid var(--dss-line); font-size: .95rem; }}
  .dss-rank:last-child {{ border-bottom: 0; }}
  .dss-pos {{ width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center;
             font-weight: 700; font-size: 13px; background: var(--dss-track); }}
  .dss-rank.first .dss-pos {{ background: {ACCENT}; color: #fff; }}
  .dss-rank b {{ font-weight: 600; }}
  .dss-rank .pct {{ text-align: right; color: var(--dss-muted); font-variant-numeric: tabular-nums; }}
  .dss-track {{ height: 10px; border-radius: 999px; background: var(--dss-track); overflow: hidden; }}
  .dss-fill {{ height: 100%; border-radius: 999px; background: {ACCENT}; }}
  .dss-legend {{ font-size: .85rem; color: var(--dss-muted); }}
  .dss-legend b {{ color: var(--dss-accent-text); }}
  .dss-stepcard {{ background: var(--dss-surface); border: 1px solid var(--dss-line); border-radius: 14px; padding: 16px; height: 100%; }}
  .dss-stepcard .n {{ width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center;
                     background: rgba(229,35,43,.16); color: var(--dss-accent-text); font-weight: 700; font-size: 13px; margin-bottom: 10px; }}
  .dss-stepcard b {{ display: block; margin-bottom: 2px; }}
  .dss-stepcard span {{ color: var(--dss-muted); font-size: .88rem; }}
  @media (max-width: 640px) {{
    .dss-rank {{ grid-template-columns: 30px 90px 1fr 52px; gap: 8px; }}
    .dss-h1 {{ font-size: 1.7rem; }}
  }}
</style>
""")


def data_uri(file):
    return "data:image/png;base64," + base64.b64encode(file.read_bytes()).decode()


def logo_html():
    """Brand logo that follows the theme: the red emblem plus a wordmark
    painted in the current text colour (white in dark mode, black in light)."""
    wordmark = data_uri(LOGO_WORDMARK)
    return f"""
    <div class="dss-logo">
      <img src="{data_uri(LOGO_EMBLEM)}" alt="Buffalo Burger">
      <div class="dss-wordmark" role="img" aria-label="Buffalo Burger"
           style="-webkit-mask-image:url({wordmark}); mask-image:url({wordmark});"></div>
    </div>
    <style>
      .dss-logo {{ width: 170px; text-align: center; }}
      .dss-logo img {{ width: 104px; display: block; margin: 0 auto 6px; }}
      .dss-wordmark {{ width: 170px; aspect-ratio: 600 / 99; background: currentColor;
          -webkit-mask-size: contain; mask-size: contain;
          -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
          -webkit-mask-position: center; mask-position: center; }}
    </style>"""


def page_header(title, lead="", step=None):
    if step is not None:
        top = (
            f'<div class="dss-top"><div class="dss-progress"><div style="width:{step * 25}%"></div></div>'
            f'<span>Step {step} of 4</span></div>'
        )
        eyebrow = f"Step {step}"
    else:
        top = ""
        eyebrow = "Learn more"
    st.html(
        f'{top}<p class="dss-eyebrow">{eyebrow}</p><div class="dss-h1">{html_escape(title)}</div>'
        + (f'<p class="dss-lead">{lead}</p>' if lead else "")
    )


def tip(text):
    st.html(f'<div class="dss-tip">💡 {text}</div>')


def step_nav(step):
    """Back / Next buttons at the bottom of a step page (step is 1-4)."""
    st.write("")
    left, _, right = st.columns([1, 1.2, 1.3])
    if step > 1:
        left.button("← Back", on_click=go_to, args=(STEP_PAGES[step - 2],),
                    width="stretch", key=f"back_{step}")
    if step < 4:
        right.button(f"Next: {STEPS[step][1]} →", type="primary", on_click=go_to,
                     args=(STEP_PAGES[step],), width="stretch", key=f"next_{step}")


def weights_card_html(weights, title="Criteria Weights Visualization",
                      subtitle="Calculated from the pairwise comparisons"):
    rows = "".join(
        f"""
        <div class="cw-row">
          <div class="cw-labels"><span class="cw-pct">{pct:.2f}%</span><span class="cw-name">{name}</span></div>
          <div class="cw-track"><div class="cw-fill" style="width:{pct:.2f}%"></div></div>
        </div>"""
        for name, pct in sorted(zip(CRITERIA, weights * 100), key=lambda item: item[1], reverse=True)
    )
    return f"""
    <style>
      .cw-card {{ --dss-surface: color-mix(in srgb, currentColor 4%, transparent);
                 --dss-line: color-mix(in srgb, currentColor 13%, transparent);
                 --dss-muted: color-mix(in srgb, currentColor 62%, transparent);
                 --dss-track: color-mix(in srgb, currentColor 12%, transparent);
                 --dss-shadow: 0 6px 20px rgba(0,0,0,.14);
                 background: var(--dss-surface); border: 1px solid var(--dss-line); border-radius: 14px;
                 padding: 18px 20px 20px; box-shadow: var(--dss-shadow); height: 100%; }}
      .cw-title {{ text-align: right; font-weight: 700; font-size: 1.1rem; margin: 0 0 4px; }}
      .cw-sub {{ text-align: right; color: var(--dss-muted); font-size: 0.85rem; margin: 0 0 12px; }}
      .cw-row {{ margin-top: 12px; }}
      .cw-labels {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }}
      .cw-pct {{ color: var(--dss-muted); font-variant-numeric: tabular-nums; }}
      .cw-name {{ font-weight: 700; }}
      .cw-track {{ height: 10px; border-radius: 999px; background: var(--dss-track);
                  display: flex; justify-content: flex-end; overflow: hidden; }}
      .cw-fill {{ height: 100%; border-radius: 999px; background: {ACCENT}; }}
    </style>
    <div class="cw-card">
      <p class="cw-title">{title}</p>
      <p class="cw-sub">{subtitle}</p>
      {rows}
    </div>"""


# =====================================================================
# Sidebar
# =====================================================================

page = st.session_state["page"]
st.session_state.setdefault("visited", set()).add(page)

with st.sidebar:
    st.html(logo_html())
    st.html('<div class="dss-brand-sub">Branch location helper</div>')

    with st.container(key="navgroup_home"):
        st.button("Home", icon=":material/home:", key="nav_home", width="stretch",
                  on_click=go_to, args=("Company Overview",))

    st.html('<div class="dss-label">Your progress</div>')
    with st.container(key="navgroup_steps"):
        for i, (target, title, subtitle) in enumerate(STEPS):
            if step_done(i):
                icon = ":material/check_circle:"
            else:
                icon = f":material/counter_{i + 1}:"
            st.button(title, icon=icon, key=f"nav_step{i}", width="stretch", help=subtitle,
                      wrap=False, on_click=go_to, args=(target,))

    st.html('<div class="dss-label">Learn more</div>')
    with st.container(key="navgroup_learn"):
        for i, (target, label, icon) in enumerate(LEARN_PAGES):
            st.button(label, icon=icon, key=f"nav_learn{i}", width="stretch", wrap=False,
                      on_click=go_to, args=(target,))

# Highlight the current page and completed steps in the sidebar
nav_css = []
if page == "Company Overview":
    active_key = "nav_home"
elif page in STEP_PAGES:
    active_key = f"nav_step{STEP_PAGES.index(page)}"
else:
    active_key = f"nav_learn{[p[0] for p in LEARN_PAGES].index(page)}"
nav_css.append(
    f".st-key-{active_key} button {{ background: rgba(229,35,43,.16) !important; }}"
    f".st-key-{active_key} button p {{ color: inherit !important; font-weight: 700 !important; }}"
    f".st-key-{active_key} [data-testid='stIconMaterial'] {{ color: {ACCENT} !important; }}"
)
for i in range(len(STEPS)):
    if step_done(i):
        nav_css.append(f".st-key-nav_step{i} [data-testid='stIconMaterial'] {{ color: {ACCENT} !important; }}")
st.html(f"<style>{''.join(nav_css)}</style>")

# Scroll back to the top whenever the page changes
if st.session_state.get("last_page") != page:
    st.session_state["last_page"] = page
    st.session_state["page_changes"] = st.session_state.get("page_changes", 0) + 1
    st.sidebar.html(
        f"""<script>
        // page change #{st.session_state["page_changes"]}
        (function () {{
          const toTop = () => {{
            const main = document.querySelector('[data-testid="stMain"]');
            if (main) main.scrollTo({{ top: 0 }});
            window.scrollTo(0, 0);
          }};
          toTop();
          setTimeout(toTop, 60);
          setTimeout(toTop, 300);
        }})();
        </script>""",
        unsafe_allow_javascript=True
    )

# Open in light mode by default. Streamlit keeps the theme in localStorage.
# On a visitor's first visit, save "Light" there and reload once; a theme the
# visitor picks from the menu afterwards is kept.
if not st.session_state.get("default_theme_checked"):
    st.session_state["default_theme_checked"] = True
    st.sidebar.html(
        """<script>
        (function () {
          try {
            if (localStorage.getItem("dssLightDefault")) return;
            localStorage.setItem("dssLightDefault", "1");
            localStorage.setItem("stActiveTheme-" + window.location.pathname + "-v2", JSON.stringify("Light"));
            window.location.reload();
          } catch (e) {}
        })();
        </script>""",
        unsafe_allow_javascript=True
    )

# Hidden button: only the Ctrl+Z shortcut is used to trigger it
st.sidebar.button(
    "Undo",
    key="undo_button",
    shortcut="Ctrl+Z",
    on_click=undo,
    disabled=not st.session_state["undo_stack"]
)

if st.session_state.pop("show_undo_toast", False):
    st.toast("Last change undone")


# =====================================================================
# Pages
# =====================================================================

if page == "Company Overview":
    company = html_escape(st.session_state["company_name"])
    st.html(
        '<p class="dss-eyebrow">Welcome</p>'
        f'<div class="dss-h1">Find the best location for the next {company} branch</div>'
        f'<p class="dss-lead">{company} is an Egyptian burger restaurant chain. Opening a branch in '
        "the wrong place ties up money in rent and fit-out for years. This tool compares the "
        "candidate locations in Alexandria: <b>AHP</b> works out what matters most, then the "
        "<b>Decision Matrix</b> and <b>TOPSIS</b> each rank the locations, and the tool tells "
        "you which one to choose.</p>"
    )

    st.write("")
    step_cols = st.columns(4)
    for i, (col, (_, title, subtitle)) in enumerate(zip(step_cols, STEPS)):
        col.html(
            f'<div class="dss-stepcard"><div class="n">{i + 1}</div>'
            f"<b>{title}</b><span>{subtitle}</span></div>"
        )

    st.write("")
    c1, c2, c3 = st.columns(3)
    c1.metric("Locations to compare", len(st.session_state["locations_data"]))
    c2.metric("Criteria", len(CRITERIA))
    c3.metric("Methods", "AHP · DM · TOPSIS")

    st.write("")
    st.button("Start: define the problem →", type="primary",
              on_click=go_to, args=(STEP_PAGES[0],))
    st.caption("Every time you change numbers and press **Save** or **Calculate**, the results update automatically.")


elif page == "A. Problem Definition":
    page_header(
        "Define the problem",
        "Tell the system who the decision is for, what needs deciding and which "
        "locations are on the table.",
        step=1
    )

    with st.container(border=True, key="card_problem"):
        st.markdown("#### The business problem")
        st.write(st.session_state["problem_statement"])
        st.markdown("""
        - **Decision to make:** choose one location for the new branch.
        - **Type of problem:** multi-criteria selection among a finite set of alternatives.
        - **Why a DSS is needed:** the criteria conflict (the cheapest site is not
          the busiest), so a structured method is needed to balance them.
        """)

    st.markdown("#### Edit the problem definition")

    current_names = st.session_state["locations_data"]["Location"].astype(str).tolist()

    count = int(st.number_input(
        "Number of alternatives",
        min_value=2,
        max_value=10,
        value=len(current_names),
        step=1,
        key=f"num_alternatives_input_{st.session_state['editor_version']}"
    ))

    with st.form("problem_definition_form"):
        company_input = st.text_input(
            "Company / organisation name",
            value=st.session_state["company_name"]
        )
        problem_input = st.text_area(
            "Problem to be solved",
            value=st.session_state["problem_statement"],
            height=110
        )

        st.markdown("**Names of the alternatives**")
        name_columns = st.columns(min(count, 5))
        name_inputs = []
        for i in range(count):
            default_name = current_names[i] if i < len(current_names) else f"Alternative {i + 1}"
            name_inputs.append(
                name_columns[i % len(name_columns)].text_input(
                    f"Alternative {i + 1}",
                    value=default_name,
                    key=f"alt_name_{i}_{st.session_state['editor_version']}"
                )
            )

        submitted = st.form_submit_button("Save & Calculate", type="primary")

    if submitted:
        names = [name.strip() for name in name_inputs]
        if not company_input.strip() or not problem_input.strip():
            st.error("Company name and problem description cannot be empty.")
        elif any(not name for name in names):
            st.error("Every alternative needs a name.")
        elif len(set(names)) != len(names):
            st.error("Alternative names must be unique.")
        else:
            old = st.session_state["locations_data"].reset_index(drop=True)
            new = old.iloc[:count].copy()
            if count > len(old):
                # New alternatives start with the median of existing data
                medians = old[CRITERIA_COLUMNS].apply(
                    pd.to_numeric, errors="coerce"
                ).median().round(0)
                extra = pd.DataFrame([medians] * (count - len(old)))
                new = pd.concat([new, extra], ignore_index=True)
            new["Location"] = names
            new = new[["Location"] + CRITERIA_COLUMNS].reset_index(drop=True)
            for column in CRITERIA_COLUMNS:
                values = pd.to_numeric(new[column], errors="coerce")
                if values.notna().all() and (values % 1 == 0).all():
                    new[column] = values.astype("int64")

            commit(
                company_name=company_input.strip(),
                problem_statement=problem_input.strip(),
                locations_data=new
            )
            st.rerun()

    step_nav(1)


elif page == "B. Data Input (Alternatives)":
    page_header(
        "Enter the data for each location",
        "One row per location. Click a cell to type a number, then press "
        "<b>Save</b>. Location names are changed in step 1.",
        step=2
    )

    with st.container(border=True, key="card_data"):
        head, b1, b2 = st.columns([4, 1, 1], vertical_alignment="center")
        head.markdown("#### Locations")
        if b1.button("Auto fill", width="stretch"):
            editor_key = f"locations_editor_{st.session_state['editor_version']}"
            current = with_unsaved_edits(st.session_state["locations_data"], editor_key)
            filled, count = autofill_empty_cells(current)
            if count:
                commit(locations_data=filled)
                st.session_state["editor_version"] += 1
                st.rerun()
            else:
                st.toast("Nothing to fill: no empty cells for the example locations.")
        if b2.button("Clear data", width="stretch"):
            commit(locations_data=empty_alternatives(
                st.session_state["locations_data"]["Location"].tolist()
            ))
            st.session_state["editor_version"] += 1
            st.rerun()

        st.html(
            '<div class="dss-legend"><b>↓</b> lower is better &nbsp;·&nbsp; '
            '<b>↑</b> higher is better &nbsp;·&nbsp; hover a column title for details</div>'
        )

        with st.form("data_input_form", border=False):
            edited_data = st.data_editor(
                st.session_state["locations_data"],
                hide_index=True,
                num_rows="fixed",
                column_config={
                    "Location": st.column_config.TextColumn("Location", disabled=True),
                    "Cost (EGP)": st.column_config.NumberColumn(
                        "Rent (EGP/month) ↓", help="Monthly rent in EGP. Lower is better.",
                        min_value=1, format="%d"
                    ),
                    "Location Score": st.column_config.NumberColumn(
                        "Accessibility (1–10) ↑", help="How easy the location is to reach, 1-10. Higher is better.",
                        min_value=1, max_value=10
                    ),
                    "Expected Customers": st.column_config.NumberColumn(
                        "Customers / day ↑", help="Expected customers per day. Higher is better.",
                        min_value=1
                    ),
                    "Setup Time (Days)": st.column_config.NumberColumn(
                        "Setup time (days) ↓", help="Days needed to prepare the branch. Lower is better.",
                        min_value=1
                    ),
                    "Competition Risk": st.column_config.NumberColumn(
                        "Competition (1–10) ↓", help="Level of competition nearby, 1-10. Lower is better.",
                        min_value=1, max_value=10
                    )
                },
                key=f"locations_editor_{st.session_state['editor_version']}",
                placeholder="—"
            )
            calculate = st.form_submit_button("Save", type="primary")

    if calculate:
        # Always save what was typed, so partial work is not lost
        commit(locations_data=edited_data.reset_index(drop=True))
        st.rerun()

    numeric = st.session_state["locations_data"][CRITERIA_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    bad = int((numeric.isna() | (numeric <= 0)).sum().sum())
    if bad and not data_is_empty():
        st.warning(
            f"Your data are saved, but {bad} cell(s) are still empty or not "
            "positive. Fill them in and press **Save** to see the results."
        )

    st.caption("The example data are hypothetical and used for educational purposes.")
    step_nav(2)



elif page == "Decision Criteria":
    page_header("The five criteria", "What each location is judged on, and whether a higher or lower value is better.")

    st.write(
        f"We use {len(CRITERIA)} criteria to evaluate the alternative locations."
    )

    criteria_df = pd.DataFrame({
        "Criterion": CRITERIA,
        "Data Column": CRITERIA_COLUMNS,
        "Description": [
            "Monthly branch rent",
            "Accessibility of the location",
            "Expected number of customers per day",
            "Time required to prepare the branch",
            "Level of competition in the area"
        ],
        "Measurement": [
            "EGP per month",
            "Score from 1 to 10",
            "Customers per day",
            "Number of days",
            "Score from 1 to 10"
        ],
        "Type": CRITERIA_TYPES
    })

    if AHP_PART is not None:
        criteria_df["AHP Weight"] = (AHP_PART["weights"] * 100).round(2).astype(str) + " %"

    st.dataframe(criteria_df, hide_index=True)

    st.subheader("Understanding the Criteria")
    st.markdown("""
    - **Cost:** lower rent is better (cost criterion).
    - **Location:** higher accessibility is better (benefit criterion).
    - **Performance:** more expected customers is better (benefit criterion).
    - **Time:** fewer setup days are better (cost criterion).
    - **Risk:** lower competition risk is better (cost criterion).
    """)

    st.info(
        "Criteria weights are not typed in directly: they are derived from "
        "the pairwise comparisons in step 3, **Set your priorities**."
    )


elif page == "Selected Techniques":
    page_header("The techniques used", "Which of the course's decision-making methods this project uses, and how they fit together.")

    st.write(
        "The course covers six decision-making techniques. This project uses **AHP** to "
        "work out how important each criterion is, then applies **two ranking techniques, "
        "the Decision Matrix and TOPSIS, to the same problem**. Each one produces its own "
        "ranking of the locations, and the two rankings are then compared."
    )

    techniques_df = pd.DataFrame({
        "Technique": [
            "Decision Matrix",
            "Decision Analysis (Uncertainty & Risk)",
            "Decision Tree",
            "AHP",
            "TOPSIS",
            "Simulation"
        ],
        "Used": ["Yes: ranking 1", "No", "No", "Yes: criteria weights", "Yes: ranking 2", "No"],
        "Reason": [
            "Scores every location on every criterion and adds up the weighted scores",
            "Needs states of nature and probabilities; our data are deterministic",
            "Suited to sequential decisions with chance events",
            "Turns judgements about importance into consistent criteria weights",
            "Ranks locations by distance to the ideal and worst solutions",
            "Needs probability distributions for uncertain inputs"
        ]
    })
    st.dataframe(techniques_df, hide_index=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("AHP")
        st.markdown("""
        **Analytical Hierarchy Process**

        1. Compare the criteria in pairs (Saaty scale 1-9).
        2. Derive the criteria weights.
        3. Check consistency (CR < 0.10).
        """)
    with col2:
        st.subheader("Decision Matrix")
        st.markdown("""
        **Weighted scoring**

        1. Normalise each criterion into shares.
        2. Multiply by the AHP weights.
        3. Add up: the highest total wins.
        """)
    with col3:
        st.subheader("TOPSIS")
        st.markdown("""
        **Similarity to the ideal solution**

        1. Vector-normalise the data.
        2. Multiply by the AHP weights.
        3. Rank by closeness to the ideal: C = S- / (S+ + S-).
        """)

    st.subheader("How the techniques fit together")
    st.markdown("""
    `Pairwise comparisons` → **AHP weights** → used by both the
    **Decision Matrix ranking** and the **TOPSIS ranking** → **comparison** → **final recommendation**
    """)


elif page == "C1. AHP Analysis":
    page_header(
        "Set your priorities",
        "Compare the criteria two at a time: how much more important is the first one "
        "than the second? Then press <b>Calculate</b>.",
        step=3
    )

    tip(
        "A value of <b>1</b> means both are equally important, <b>3</b> means the first "
        "is a bit more important, <b>5</b> clearly more, <b>9</b> extremely more. "
        "If the second one matters more, enter a fraction such as <b>0.333</b> (= 1/3)."
    )
    st.write("")

    comparisons_df = pd.DataFrame({
        "Comparison": [f"{a} vs {b}" for a, b, _ in DEFAULT_PAIRS],
        "Importance": st.session_state["pairwise_values"]
    })

    with st.container(border=True, key="card_ahp"):
        head, b1, b2 = st.columns([4, 1, 1], vertical_alignment="center")
        head.markdown("#### Compare the criteria")
        ahp_editor_key = f"ahp_comparisons_{st.session_state['editor_version']}"
        if b1.button("Auto fill", width="stretch", key="ahp_autofill"):
            current = pairwise_with_unsaved_edits(st.session_state["pairwise_values"], ahp_editor_key)
            filled_values, count = autofill_pairwise(current)
            if count:
                commit(pairwise_values=filled_values)
                st.session_state["editor_version"] += 1
                st.rerun()
            else:
                st.toast("Nothing to fill: every comparison already has a value.")
        if b2.button("Clear data", width="stretch", key="ahp_clear"):
            commit(pairwise_values=[float("nan")] * len(DEFAULT_PAIRS))
            st.session_state["ahp_calculated"] = False
            st.session_state["editor_version"] += 1
            st.rerun()

        with st.form("ahp_form", border=False):
            edited_comparisons = st.data_editor(
                comparisons_df,
                hide_index=True,
                num_rows="fixed",
                column_config={
                    "Comparison": st.column_config.TextColumn(disabled=True),
                    "Importance": st.column_config.NumberColumn(
                        min_value=1 / 9, max_value=9.0, step=0.001, format="%.3f"
                    )
                },
                key=ahp_editor_key,
                placeholder="—"
            )
            ahp_submit = st.form_submit_button("Calculate", type="primary")

    if ahp_submit:
        values = pd.to_numeric(edited_comparisons["Importance"], errors="coerce").to_numpy(dtype=float)
        entered = values[np.isfinite(values)]
        if ((entered < 1 / 9 - 1e-9) | (entered > 9)).any():
            st.error("Please enter values between 1/9 (0.111) and 9.")
        else:
            # Always save what was typed, so partial work is not lost
            commit(pairwise_values=values.tolist())
            st.session_state["ahp_calculated"] = bool(np.isfinite(values).all())
            st.rerun()

    missing = int((~np.isfinite(np.array(st.session_state["pairwise_values"], dtype=float))).sum())
    if 0 < missing < len(DEFAULT_PAIRS):
        st.warning(
            f"Your comparisons are saved, but {missing} of them are still empty. "
            "Fill them in and press **Calculate** to see the weights."
        )

    # Results stay hidden until Calculate has been pressed
    if AHP_PART is not None and st.session_state.get("ahp_calculated", False):
        st.write("")
        st.html(weights_card_html(AHP_PART["weights"], title="What matters most",
                                  subtitle="Criteria weights from your comparisons"))
        cr_value = AHP_PART["ahp"]["cr"]
        if cr_value < 0.10:
            st.success(f"Your answers are consistent (CR = {cr_value:.3f}, below 0.10).")
        else:
            st.warning(
                f"Your answers contradict each other a bit (CR = {cr_value:.3f}, should be "
                "below 0.10). Try adjusting some comparisons."
            )
        st.button("See the full AHP calculation →", on_click=go_to, args=("AHP Details",))

    step_nav(3)


elif page == "AHP Details":
    page_header(
        "How AHP works out the weights",
        "Every step of the AHP calculation behind your priorities in step 3."
    )

    with st.expander("Saaty's scale"):
        st.markdown("""
        | Value | Meaning |
        |---|---|
        | 1 | Equal importance |
        | 3 | Moderate importance of the first over the second |
        | 5 | Strong importance |
        | 7 | Very strong importance |
        | 9 | Extreme importance |
        | 2, 4, 6, 8 | Intermediate values |
        | 1/3, 1/5 ... | The second criterion is more important (enter e.g. 0.333) |
        """)

    if AHP_PART is None or not st.session_state.get("ahp_calculated", False):
        st.info("Fill in every comparison and press **Calculate** in step 3, **Set your priorities**, to see the calculations.")
        st.button("Go to step 3 →", type="primary", on_click=go_to, args=("C1. AHP Analysis",))
        st.stop()

    ahp = AHP_PART["ahp"]
    matrix = AHP_PART["pair_matrix"]
    weights = AHP_PART["weights"]
    n = len(CRITERIA)

    st.subheader("1. Your Pairwise Comparisons")
    st.dataframe(
        pd.DataFrame({
            "Comparison": [f"{a} vs {b}" for a, b, _ in DEFAULT_PAIRS],
            "Importance": st.session_state["pairwise_values"]
        }).round(3),
        hide_index=True
    )

    st.subheader("2. Complete Pairwise Comparison Matrix")
    st.latex(r"a_{ji} = \frac{1}{a_{ij}}, \qquad a_{ii} = 1")
    matrix_df = pd.DataFrame(matrix, index=CRITERIA, columns=CRITERIA)
    matrix_df.loc["Column Sum"] = ahp["column_sums"]
    st.dataframe(matrix_df.round(4))

    st.subheader("3. Normalized Matrix")
    st.latex(r"n_{ij} = \frac{a_{ij}}{\sum_{k} a_{kj}}")
    st.dataframe(pd.DataFrame(ahp["normalized"], index=CRITERIA, columns=CRITERIA).round(4))

    st.subheader("4. Criteria Weights")
    st.latex(r"w_i = \frac{1}{n}\sum_{j} n_{ij}")
    weights_df = pd.DataFrame({
        "Criterion": CRITERIA,
        "Weight": weights,
        "Percentage": weights * 100
    })
    col1, col2 = st.columns([1, 1])
    col1.dataframe(weights_df.round(4), hide_index=True)
    col2.html(weights_card_html(weights, subtitle="Calculated from the pairwise comparisons above"))

    st.subheader("5. Consistency Check")
    st.latex(
        r"\lambda_{max} = \frac{1}{n}\sum_i \frac{(A w)_i}{w_i}, \quad "
        r"CI = \frac{\lambda_{max} - n}{n - 1}, \quad CR = \frac{CI}{RI}"
    )
    consistency_df = pd.DataFrame({
        "Criterion": CRITERIA,
        "Weighted Sum (A·w)": ahp["weighted_sum"],
        "Weight (w)": weights,
        "(A·w) / w": ahp["consistency_vector"]
    })
    st.dataframe(consistency_df.round(4), hide_index=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lambda Max", f"{ahp['lambda_max']:.4f}")
    c2.metric("Consistency Index", f"{ahp['ci']:.4f}")
    c3.metric(f"Random Index (n={n})", f"{ahp['ri']:.2f}")
    c4.metric("Consistency Ratio", f"{ahp['cr']:.4f}")

    if ahp["cr"] < 0.10:
        st.success("CR < 0.10: the comparison matrix is consistent.")
    else:
        st.warning(
            "CR ≥ 0.10: the comparison matrix is inconsistent. "
            "Please review your comparisons."
        )


elif page == "Decision Matrix":
    page_header(
        "How the Decision Matrix ranks the locations",
        "The first ranking method: give each location a score on every criterion, "
        "multiply each score by the AHP weight and add them up. The highest total wins."
    )

    if RESULTS is None:
        show_invalid_data_error()
        st.stop()

    names = RESULTS["names"]
    weights = RESULTS["weights"]
    norm = RESULTS["dm_norm"]

    st.subheader("1. Decision Matrix and Weights")
    st.dataframe(pd.DataFrame(RESULTS["X"], index=names, columns=CRITERIA))
    st.caption(
        "Weights from AHP: " + ", ".join(
            f"{c} = {w:.4f}" for c, w in zip(CRITERIA, weights)
        )
    )

    st.subheader("2. Normalized Scores")
    st.write(
        "The criteria use different units (EGP, days, customers), so each column is "
        "turned into shares that add up to 1. For cost criteria (rent, setup time, "
        "competition) the value is inverted first, so a lower value gets a bigger share."
    )
    st.latex(
        r"\text{Benefit: } s_{ij} = \frac{x_{ij}}{\sum_k x_{kj}} \qquad "
        r"\text{Cost: } s_{ij} = \frac{1/x_{ij}}{\sum_k 1/x_{kj}}"
    )
    st.dataframe(pd.DataFrame(norm, index=names, columns=CRITERIA).round(4))

    st.subheader("3. Weighted Scores and Total")
    st.latex(r"\text{Score}_i = \sum_j w_j \, s_{ij}")
    weighted_columns = [f"{c} ×{w * 100:.1f}%" for c, w in zip(CRITERIA, weights)]
    contrib_df = pd.DataFrame(norm * weights, index=names, columns=weighted_columns)
    contrib_df["Total Score"] = RESULTS["dm_scores"]
    contrib_df["Rank"] = RESULTS["dm_rank"]
    st.dataframe(contrib_df.sort_values("Rank").round(4))

    dm_best = names[int(np.argmax(RESULTS["dm_scores"]))]
    st.success(f"Decision Matrix recommends: **{dm_best}**")

    st.subheader("4. Chart")
    st.bar_chart(
        pd.Series(RESULTS["dm_scores"], index=names, name="Score").sort_values(ascending=False),
        y_label="Decision Matrix score"
    )

    st.subheader("5. Verification")
    checks = pd.DataFrame({
        "Check": [
            "Each normalized column sums to 1",
            "AHP weights sum to 1",
            "Total scores sum to 1"
        ],
        "Result": [
            "Pass" if np.allclose(norm.sum(axis=0), 1) else "Fail",
            "Pass" if np.isclose(weights.sum(), 1) else "Fail",
            "Pass" if np.isclose(RESULTS["dm_scores"].sum(), 1) else "Fail"
        ]
    })
    st.dataframe(checks, hide_index=True)

    with st.expander(f"Manual worked example for {dm_best}"):
        i = names.index(dm_best)
        X = RESULTS["X"]
        steps = []
        for j, criterion in enumerate(CRITERIA):
            column = X[:, j]
            column_total = column.sum() if IS_BENEFIT[j] else (1 / column).sum()
            steps.append({
                "Criterion": criterion,
                "Type": CRITERIA_TYPES[j],
                "x": X[i, j],
                "Value used (x or 1/x)": X[i, j] if IS_BENEFIT[j] else 1 / X[i, j],
                "Column total": column_total,
                "Share s": norm[i, j],
                "Weight w": weights[j],
                "w × s": weights[j] * norm[i, j]
            })
        steps_df = pd.DataFrame(steps)
        st.dataframe(steps_df.round(6), hide_index=True)
        st.markdown(
            "Score = " + " + ".join(f"{v:.4f}" for v in steps_df["w × s"])
            + f" = **{steps_df['w × s'].sum():.4f}**"
        )


elif page == "C2. TOPSIS Analysis":
    page_header("How TOPSIS ranks the locations",
                "TOPSIS scores each location by how close it is to a perfect location "
                "and how far it is from the worst one, using the AHP weights.")

    st.write(
        "TOPSIS ranks the alternative locations using the criteria weights "
        "calculated by AHP. Change the data in step 2 or the "
        "comparisons in step 3 and press **Save** or **Calculate** to "
        "update these results."
    )

    if RESULTS is None:
        show_invalid_data_error()
        st.stop()

    tp = RESULTS["topsis"]
    names = RESULTS["names"]
    weights = RESULTS["weights"]

    st.subheader("0. Decision Matrix and Weights")
    dm_df = pd.DataFrame(RESULTS["X"], index=names, columns=CRITERIA)
    st.dataframe(dm_df)
    st.caption(
        "Weights from AHP: " + ", ".join(
            f"{c} = {w:.4f}" for c, w in zip(CRITERIA, weights)
        )
    )

    st.subheader("1. Normalized Decision Matrix")
    st.latex(r"r_{ij} = \frac{x_{ij}}{\sqrt{\sum_k x_{kj}^2}}")
    st.dataframe(pd.DataFrame(tp["normalized"], index=names, columns=CRITERIA).round(4))

    st.subheader("2. Weighted Normalized Matrix")
    st.latex(r"v_{ij} = w_j \, r_{ij}")
    weighted_columns = [f"{c} ×{w * 100:.1f}%" for c, w in zip(CRITERIA, weights)]
    st.dataframe(pd.DataFrame(tp["weighted"], index=names, columns=weighted_columns).round(4))

    st.subheader("3. Ideal Best and Ideal Worst")
    st.latex(
        r"A^+_j = \begin{cases}\max_i v_{ij} & \text{benefit}\\ \min_i v_{ij} & \text{cost}\end{cases}"
        r"\qquad "
        r"A^-_j = \begin{cases}\min_i v_{ij} & \text{benefit}\\ \max_i v_{ij} & \text{cost}\end{cases}"
    )
    ideal_df = pd.DataFrame(
        [tp["ideal_best"], tp["ideal_worst"]],
        index=["Ideal Best (A+)", "Ideal Worst (A-)"],
        columns=CRITERIA
    )
    st.dataframe(ideal_df.round(4))

    st.subheader("4. Separation Measures and Closeness Coefficient")
    st.latex(
        r"S^+_i = \sqrt{\sum_j (v_{ij} - A^+_j)^2}, \quad "
        r"S^-_i = \sqrt{\sum_j (v_{ij} - A^-_j)^2}, \quad "
        r"C_i = \frac{S^-_i}{S^+_i + S^-_i}"
    )
    results_df = pd.DataFrame({
        "Location": names,
        "Distance to Best (S+)": tp["s_plus"],
        "Distance to Worst (S-)": tp["s_minus"],
        "Closeness Coefficient": tp["closeness"],
        "Rank": RESULTS["topsis_rank"]
    }).sort_values("Rank").reset_index(drop=True)
    st.dataframe(results_df.round(4), hide_index=True)

    best = results_df.iloc[0]
    st.success(
        f"TOPSIS recommends: **{best['Location']}** "
        f"(Closeness Coefficient: {best['Closeness Coefficient']:.4f})"
    )

    st.subheader("5. Charts")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Closeness coefficient**")
        st.bar_chart(results_df.set_index("Location")["Closeness Coefficient"], y_label="C")
    with col2:
        st.markdown("**Distance to ideal best vs ideal worst**")
        st.bar_chart(
            results_df.set_index("Location")[["Distance to Best (S+)", "Distance to Worst (S-)"]],
            stack=False
        )

    st.subheader("6. Verification")
    column_norms = np.sqrt((tp["normalized"] ** 2).sum(axis=0))
    checks = pd.DataFrame({
        "Check": [
            "Each normalized column has length 1",
            "AHP weights sum to 1",
            "All closeness coefficients are between 0 and 1",
            "S+ and S- are non-negative"
        ],
        "Result": [
            "Pass" if np.allclose(column_norms, 1) else "Fail",
            "Pass" if np.isclose(weights.sum(), 1) else "Fail",
            "Pass" if ((tp["closeness"] >= 0) & (tp["closeness"] <= 1)).all() else "Fail",
            "Pass" if (tp["s_plus"] >= 0).all() and (tp["s_minus"] >= 0).all() else "Fail"
        ]
    })
    st.dataframe(checks, hide_index=True)

    with st.expander(f"Manual worked example for {best['Location']}"):
        i = names.index(best["Location"])
        steps = []
        for j, criterion in enumerate(CRITERIA):
            steps.append({
                "Criterion": criterion,
                "x": RESULTS["X"][i, j],
                "Column norm": tp["norms"][j],
                "r = x / norm": tp["normalized"][i, j],
                "v = w × r": tp["weighted"][i, j],
                "(v - A+)²": (tp["weighted"][i, j] - tp["ideal_best"][j]) ** 2,
                "(v - A-)²": (tp["weighted"][i, j] - tp["ideal_worst"][j]) ** 2
            })
        steps_df = pd.DataFrame(steps)
        st.dataframe(steps_df.round(6), hide_index=True)
        s_plus_manual = np.sqrt(steps_df["(v - A+)²"].sum())
        s_minus_manual = np.sqrt(steps_df["(v - A-)²"].sum())
        st.markdown(
            f"S+ = √{steps_df['(v - A+)²'].sum():.6f} = **{s_plus_manual:.4f}**, "
            f"S- = √{steps_df['(v - A-)²'].sum():.6f} = **{s_minus_manual:.4f}**, "
            f"C = {s_minus_manual:.4f} / ({s_plus_manual:.4f} + {s_minus_manual:.4f}) "
            f"= **{s_minus_manual / (s_plus_manual + s_minus_manual):.4f}**"
        )
        st.caption(
            "The hand calculation matches the program's result. Small differences "
            "in a manual calculation come only from rounding intermediate values."
        )


elif page == "Techniques Comparison":
    page_header("Compare the two methods", "The Decision Matrix and TOPSIS side by side: do they pick the same location?")

    if RESULTS is None:
        show_invalid_data_error()
        st.stop()

    names = RESULTS["names"]
    n_alt = len(names)

    st.subheader("1. Side-by-side Rankings")
    compare_df = pd.DataFrame({
        "Alternative": names,
        "Decision Matrix Score": RESULTS["dm_scores"],
        "Decision Matrix Rank": RESULTS["dm_rank"],
        "TOPSIS Closeness": RESULTS["topsis"]["closeness"],
        "TOPSIS Rank": RESULTS["topsis_rank"]
    })
    compare_df["Rank Difference"] = compare_df["Decision Matrix Rank"] - compare_df["TOPSIS Rank"]
    compare_df = compare_df.sort_values("TOPSIS Rank").reset_index(drop=True)
    st.dataframe(compare_df.round(4), hide_index=True)

    d = (RESULTS["dm_rank"] - RESULTS["topsis_rank"]).astype(float)
    spearman = 1 - 6 * (d ** 2).sum() / (n_alt * (n_alt ** 2 - 1))

    dm_best = names[int(np.argmin(RESULTS["dm_rank"]))]
    topsis_best = names[int(np.argmin(RESULTS["topsis_rank"]))]

    c1, c2, c3 = st.columns(3)
    c1.metric("Decision Matrix best", dm_best)
    c2.metric("TOPSIS best", topsis_best)
    c3.metric("Rank correlation (Spearman)", f"{spearman:.3f}")

    st.subheader("2. Charts")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Decision Matrix score**")
        st.bar_chart(pd.Series(RESULTS["dm_scores"], index=names, name="Decision Matrix Score"))
    with col2:
        st.markdown("**TOPSIS closeness coefficient**")
        st.bar_chart(pd.Series(RESULTS["topsis"]["closeness"], index=names, name="TOPSIS C"))

    st.markdown("**Rank given by each method (1 = best)**")
    st.bar_chart(
        compare_df.set_index("Alternative")[["Decision Matrix Rank", "TOPSIS Rank"]],
        stack=False
    )

    st.subheader("3. Do the two methods agree?")
    same_ranking = (RESULTS["dm_rank"] == RESULTS["topsis_rank"]).all()
    if same_ranking:
        st.success(
            "Both methods produce exactly the same ranking. The decision is "
            "robust: it does not depend on which technique is used."
        )
    elif dm_best == topsis_best:
        st.info(
            f"Both methods choose **{dm_best}** as the best location, but "
            "the order of some lower-ranked alternatives differs."
        )
    else:
        st.warning(
            f"The methods disagree: the Decision Matrix chooses **{dm_best}** while TOPSIS "
            f"chooses **{topsis_best}**."
        )


elif page == "D. Final Recommendation":
    page_header(
        "Here is the best location",
        "The recommendation combines the Decision Matrix and TOPSIS rankings. Change any input "
        "and press <b>Save</b> or <b>Calculate</b> to see it update.",
        step=4
    )

    if RESULTS is None:
        show_invalid_data_error()
        step_nav(4)
        st.stop()

    summary = RESULTS["summary"]
    names = RESULTS["names"]
    X = RESULTS["X"]
    weights = RESULTS["weights"]
    n_alt = len(names)

    best_name = summary.iloc[0]["Alternative"]
    best_idx = names.index(best_name)
    dm_first = RESULTS["dm_rank"][best_idx] == 1
    topsis_first = RESULTS["topsis_rank"][best_idx] == 1
    closeness = RESULTS["topsis"]["closeness"]

    positions = criterion_positions(X, best_idx)
    order = list(np.argsort(-weights))

    def ordinal(k):
        return {1: "Best", 2: "2nd best", 3: "3rd best"}.get(k, f"{k}th")

    strengths, weaknesses = [], []
    for j in order:
        item = (
            f"<b>{CRITERIA[j]}</b> ({weights[j] * 100:.0f}% weight): "
            f"{format_value(CRITERIA_COLUMNS[j], X[best_idx, j])}, "
            f"{ordinal(positions[j]).lower()} of {n_alt}"
        )
        if positions[j] <= (n_alt + 1) // 2:
            strengths.append(item)
        else:
            weaknesses.append(item)

    if dm_first and topsis_first:
        badge = "✓ Both methods agree"
    elif dm_first or topsis_first:
        badge = f"✓ Ranked first by {'the Decision Matrix' if dm_first else 'TOPSIS'}, best overall"
    else:
        badge = "✓ Best combined position"

    why_items = "".join(f"<li>{s}</li>" for s in strengths[:2])

    col1, col2 = st.columns(2)
    col1.html(f"""
    <div class="dss-card dss-winner">
      <div class="lbl">🏆 Recommended location</div>
      <div class="name">{html_escape(best_name)}</div>
      <span class="dss-badge">{badge}</span>
      <ul class="dss-why">{why_items}</ul>
      <div class="dss-stats">
        <div class="dss-stat"><b>#{int(RESULTS['dm_rank'][best_idx])}</b><span>Decision Matrix rank</span></div>
        <div class="dss-stat"><b>#{int(RESULTS['topsis_rank'][best_idx])}</b><span>TOPSIS rank</span></div>
        <div class="dss-stat"><b>{closeness[best_idx] * 100:.0f}%</b><span>Closeness to ideal</span></div>
      </div>
    </div>""")
    col2.html(weights_card_html(weights, title="What matters most",
                                subtitle="Criteria weights from your AHP comparisons"))

    st.write("")
    ranking_rows = "".join(
        f'<div class="dss-rank{" first" if i == 0 else ""}"><span class="dss-pos">{i + 1}</span>'
        f'<b>{html_escape(row["Alternative"])}</b>'
        f'<div class="dss-track"><div class="dss-fill" style="width:{row["TOPSIS Closeness"] * 100:.1f}%"></div></div>'
        f'<span class="pct">{row["TOPSIS Closeness"] * 100:.1f}%</span></div>'
        for i, row in summary.iterrows()
    )
    st.html(f"""
    <div class="dss-card">
      <h3>Full ranking</h3>
      <p class="sub">Final order of all locations. Bars show TOPSIS closeness to the ideal location.</p>
      {ranking_rows}
    </div>""")

    st.write("")
    with st.container(border=True, key="card_why"):
        st.markdown(f"#### Why {best_name}?")
        if dm_first and topsis_first:
            st.write("Both the Decision Matrix and TOPSIS rank it first, so the recommendation does not depend on the method used.")
        elif dm_first or topsis_first:
            st.write("One method ranks it first and the other close behind, giving it the best combined position.")
        else:
            st.write("Neither method ranks it first on its own, but it has the best average position across both.")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**👍 Strengths**")
            st.html("<ul class='dss-why'>" + ("".join(f"<li>{s}</li>" for s in strengths) or "<li>None</li>") + "</ul>")
        with c2:
            st.markdown("**👎 Weaknesses**")
            st.html("<ul class='dss-why'>" + ("".join(f"<li>{w}</li>" for w in weaknesses) or "<li>None</li>") + "</ul>")

        if n_alt > 1:
            runner_up = summary.iloc[1]["Alternative"]
            margin = closeness[best_idx] - closeness[names.index(runner_up)]
            if abs(margin) < 0.05:
                st.warning(
                    f"**{runner_up}** is a close second (gap of {margin * 100:.1f} points). "
                    "A small change in the data or priorities could swap them, so double-check "
                    "the numbers for these two locations."
                )
            else:
                st.success(
                    f"**{best_name}** leads the runner-up, **{runner_up}**, by "
                    f"{margin * 100:.1f} points: a clear lead."
                )

    with st.expander("Show the full results table and charts"):
        st.caption(
            "Final rank = best average of the Decision Matrix rank and the TOPSIS rank; "
            "ties are broken by the TOPSIS closeness coefficient."
        )
        st.dataframe(summary.round(4), hide_index=True)
        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("**TOPSIS closeness coefficient**")
            st.bar_chart(summary.set_index("Alternative")["TOPSIS Closeness"])
        with ch2:
            st.markdown("**Decision Matrix score**")
            st.bar_chart(summary.set_index("Alternative")["Decision Matrix Score"])

    st.caption(
        "This recommendation is based on hypothetical educational data, "
        f"not actual {st.session_state['company_name']} business data."
    )
    step_nav(4)


elif page == "Limitations and Conclusion":
    page_header("Limitations and conclusion", "What this tool can and cannot tell you.")

    st.subheader("Project Limitations")
    st.markdown("""
    - The numerical data are hypothetical and not real company data.
    - The results depend on the decision-maker's judgements in AHP.
    - Changes in criteria weights may affect the final ranking.
    - The Decision Matrix and TOPSIS normalise data differently, so they can rank close
      alternatives in a different order.
    - Both methods assume the data are known with certainty; uncertainty
      (e.g. in expected customers) is not modelled.
    - The system evaluates only the listed alternatives and five criteria;
      other business factors may influence the actual decision.
    """)

    st.divider()

    st.subheader("Conclusion")
    company = st.session_state["company_name"]
    final_text = ""
    if RESULTS is not None:
        final_text = (
            f" With the current inputs, the recommended location is "
            f"**{RESULTS['summary'].iloc[0]['Alternative']}**."
        )

    st.markdown(f"""
    This Decision Support System helps {company} evaluate potential
    locations for a new branch in Alexandria.

    AHP is used to calculate the importance of the decision criteria. The
    Decision Matrix then produces a first ranking of the locations by adding
    up their weighted scores, while TOPSIS produces a second ranking based on
    each location's distance to the ideal and worst solutions. Comparing the
    two rankings shows how robust the decision is.{final_text}

    By combining these techniques, the system provides a structured,
    transparent and interactive approach to selecting the most suitable location.
    """)

    st.info(
        "The final recommendation is based on hypothetical educational data "
        f"and should not be considered an actual {company} expansion decision."
    )
