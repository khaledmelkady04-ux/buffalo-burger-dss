import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(
    page_title="Buffalo Burger DSS",
    page_icon="🍔",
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

NAV_PAGES = [
    "Company Overview",
    "A. Problem Definition",
    "B. Data Input (Alternatives)",
    "Decision Criteria",
    "Selected Techniques",
    "C1. AHP Analysis",
    "C2. TOPSIS Analysis",
    "Techniques Comparison",
    "D. Final Recommendation",
    "Limitations and Conclusion"
]


# =====================================================================
# Session state (committed inputs; updated only when "Calculate" is pressed)
# =====================================================================

def init_state():
    ss = st.session_state
    if "company_name" not in ss:
        ss["company_name"] = "Buffalo Burger"
    if "problem_statement" not in ss:
        ss["problem_statement"] = DEFAULT_PROBLEM
    if "locations_data" not in ss:
        ss["locations_data"] = DEFAULT_ALTERNATIVES.copy()
    if "pairwise_values" not in ss:
        ss["pairwise_values"] = [float(v) for _, _, v in DEFAULT_PAIRS]


init_state()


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


def ahp_local_priorities(X):
    """
    Local priority of each alternative under each criterion.
    Benefit criterion: p = x / sum(x)
    Cost criterion:    p = (1/x) / sum(1/x)
    This equals the principal eigenvector of the pairwise matrix
    built from the ratios of the data values (a perfectly consistent matrix).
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


def run_analysis():
    """Run AHP and TOPSIS on the committed inputs. Returns None if data are invalid."""
    df = st.session_state["locations_data"].reset_index(drop=True)
    X = get_decision_matrix(df)
    if X is None:
        return None

    names = df["Location"].astype(str).tolist()
    pair_matrix = build_pairwise_matrix(st.session_state["pairwise_values"])
    ahp = ahp_criteria_weights(pair_matrix)
    weights = ahp["weights"]
    eig_weights, eig_lambda = ahp_eigenvector_weights(pair_matrix)

    local = ahp_local_priorities(X)
    ahp_scores = local @ weights

    tp = topsis(X, weights)

    ahp_rank = rank_desc(ahp_scores)
    topsis_rank = rank_desc(tp["closeness"])
    average_rank = (ahp_rank + topsis_rank) / 2

    summary = pd.DataFrame({
        "Alternative": names,
        "AHP Score": ahp_scores,
        "AHP Rank": ahp_rank,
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
        "eig_weights": eig_weights,
        "eig_lambda": eig_lambda,
        "local": local,
        "ahp_scores": ahp_scores,
        "ahp_rank": ahp_rank,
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


def show_invalid_data_error():
    st.error(
        "The alternatives data contain empty, zero or negative values. "
        "Go to **B. Data Input** and enter positive numbers for every "
        "criterion, then press **Calculate**."
    )


RESULTS = run_analysis()


# =====================================================================
# Sidebar
# =====================================================================

st.sidebar.title(f"🍔 {st.session_state['company_name']} DSS")

page = st.sidebar.radio("Navigation", NAV_PAGES)

st.sidebar.divider()
if RESULTS is not None:
    top = RESULTS["summary"].iloc[0]
    st.sidebar.caption("Current recommendation")
    st.sidebar.markdown(f"**🏆 {top['Alternative']}**")
    cr_value = RESULTS["ahp"]["cr"]
    st.sidebar.caption(
        f"AHP CR = {cr_value:.3f} "
        f"({'consistent' if cr_value < 0.10 else 'inconsistent'})"
    )
else:
    st.sidebar.warning("Input data are invalid.")


# =====================================================================
# Pages
# =====================================================================

if page == "Company Overview":
    company = st.session_state["company_name"]
    st.title(f"🍔 {company}")
    st.subheader("Decision Support System for Branch Location Selection")

    st.write(
        f"{company} is an Egyptian burger restaurant chain with branches "
        "across the country. As the company grows, it must decide where to "
        "open new branches. A poor location choice ties up capital in rent "
        "and fit-out costs for years, so the decision benefits from a "
        "structured, transparent method."
    )

    st.info(
        "This system helps select the best location for a new "
        f"{company} branch in Alexandria using two decision-making "
        "techniques: **AHP** and **TOPSIS**."
    )

    if RESULTS is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Alternatives", len(RESULTS["names"]))
        c2.metric("Criteria", len(CRITERIA))
        c3.metric("Techniques", "AHP + TOPSIS")

    st.subheader("How to use this DSS")
    st.markdown("""
    1. **A. Problem Definition:** enter the company name, the problem,
       the number of alternatives and their names.
    2. **B. Data Input:** enter or edit the data for each alternative,
       then press **Calculate**.
    3. **C. Apply Decision Techniques:** review or edit the AHP pairwise
       comparisons (criteria weights) and see every AHP and TOPSIS step.
    4. **D. Results & Recommendation:** see the ranking, charts, the
       comparison between the two techniques and the recommended decision.

    Every time you change numbers and press **Calculate**, all results
    update automatically.
    """)


elif page == "A. Problem Definition":
    st.title("A. Problem Definition")

    st.subheader("Business Problem")
    st.write(st.session_state["problem_statement"])

    st.markdown("""
    - **Decision to make:** choose one location for the new branch.
    - **Type of problem:** multi-criteria selection among a finite set of alternatives.
    - **Why a DSS is needed:** the criteria conflict (the cheapest site is not
      the busiest), so a structured method is needed to balance them.
    """)

    st.divider()
    st.subheader("Edit the problem definition")

    current_names = st.session_state["locations_data"]["Location"].astype(str).tolist()

    count = int(st.number_input(
        "Number of alternatives",
        min_value=2,
        max_value=10,
        value=len(current_names),
        step=1,
        key="num_alternatives_input"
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
                    key=f"alt_name_{i}"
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

            st.session_state["company_name"] = company_input.strip()
            st.session_state["problem_statement"] = problem_input.strip()
            st.session_state["locations_data"] = new
            st.success(
                "Problem definition saved. New alternatives start with median "
                "values; edit them in **B. Data Input**."
            )
            st.rerun()


elif page == "B. Data Input (Alternatives)":
    st.title("B. Data Input - Available Alternatives")

    st.write(
        "Edit the data for each alternative location, then press "
        "**Calculate** to update all results. Alternative names are "
        "changed in **A. Problem Definition**."
    )

    with st.form("data_input_form"):
        edited_data = st.data_editor(
            st.session_state["locations_data"],
            hide_index=True,
            num_rows="fixed",
            column_config={
                "Location": st.column_config.TextColumn(disabled=True),
                "Cost (EGP)": st.column_config.NumberColumn(
                    help="Monthly rent in EGP (lower is better)", min_value=1, format="%d"
                ),
                "Location Score": st.column_config.NumberColumn(
                    help="Accessibility, 1-10 (higher is better)", min_value=1, max_value=10
                ),
                "Expected Customers": st.column_config.NumberColumn(
                    help="Customers per day (higher is better)", min_value=1
                ),
                "Setup Time (Days)": st.column_config.NumberColumn(
                    help="Days to prepare the branch (lower is better)", min_value=1
                ),
                "Competition Risk": st.column_config.NumberColumn(
                    help="Competition level, 1-10 (lower is better)", min_value=1, max_value=10
                )
            },
            key="locations_editor"
        )
        calculate = st.form_submit_button("Calculate", type="primary")

    if calculate:
        if get_decision_matrix(edited_data) is None:
            st.error("Please enter a positive number in every cell.")
        else:
            st.session_state["locations_data"] = edited_data.reset_index(drop=True)
            st.rerun()

    st.caption("All numerical values are hypothetical and used for educational purposes.")

    if RESULTS is None:
        show_invalid_data_error()
    else:
        st.subheader("Updated results")
        preview = RESULTS["summary"][
            ["Final Rank", "Alternative", "AHP Rank", "TOPSIS Rank"]
        ]
        st.dataframe(preview, hide_index=True)
        st.success(f"Current recommendation: **{RESULTS['summary'].iloc[0]['Alternative']}**")


elif page == "Decision Criteria":
    st.title("Decision Criteria")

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

    if RESULTS is not None:
        criteria_df["AHP Weight"] = (RESULTS["weights"] * 100).round(2).astype(str) + " %"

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
        "the pairwise comparisons on the **C1. AHP Analysis** page."
    )


elif page == "Selected Techniques":
    st.title("Selected Techniques")

    st.write(
        "The course covers six decision-making techniques. "
        "This project applies **two of them, AHP and TOPSIS, to the same "
        "problem**. Each technique produces its own full ranking of the "
        "alternatives, and the two rankings are then compared."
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
        "Used": ["No", "No", "No", "Yes", "Yes", "No"],
        "Reason": [
            "Needs weights set by hand; AHP derives them more rigorously",
            "Needs states of nature and probabilities; our data are deterministic",
            "Suited to sequential decisions with chance events",
            "Turns expert judgement into consistent criteria weights and ranks alternatives",
            "Ranks alternatives by distance to the ideal and anti-ideal solutions",
            "Needs probability distributions for uncertain inputs"
        ]
    })
    st.dataframe(techniques_df, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("AHP")
        st.markdown("""
        **Analytical Hierarchy Process**

        1. Compare the criteria in pairs (Saaty scale 1-9).
        2. Derive the criteria weights and check consistency (CR < 0.10).
        3. Compute each alternative's local priority under every criterion.
        4. Global score = weighted sum of the local priorities.
        """)
    with col2:
        st.subheader("TOPSIS")
        st.markdown("""
        **Technique for Order Preference by Similarity to Ideal Solution**

        1. Vector-normalise the decision matrix.
        2. Multiply by the AHP criteria weights.
        3. Find the ideal best (A+) and ideal worst (A-) solutions.
        4. Rank by closeness coefficient C = S- / (S+ + S-).
        """)

    st.subheader("How the two techniques fit together")
    st.markdown("""
    `Pairwise comparisons` → **AHP weights** → used by both
    **AHP ranking** and **TOPSIS ranking** → **comparison** → **final recommendation**
    """)


elif page == "C1. AHP Analysis":
    st.title("C1. AHP - Analytical Hierarchy Process")

    st.write(
        "Modify the pairwise comparisons below and press **Calculate**. "
        "The reciprocal values, weights, consistency check and AHP "
        "ranking of the alternatives update automatically."
    )

    st.subheader("1. Editable Pairwise Comparisons")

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

    comparisons_df = pd.DataFrame({
        "Comparison": [f"{a} vs {b}" for a, b, _ in DEFAULT_PAIRS],
        "Importance": st.session_state["pairwise_values"]
    })

    with st.form("ahp_form"):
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
            key="ahp_comparisons"
        )
        ahp_submit = st.form_submit_button("Calculate", type="primary")

    if ahp_submit:
        values = pd.to_numeric(edited_comparisons["Importance"], errors="coerce").to_numpy()
        if not np.isfinite(values).all() or (values < 1 / 9 - 1e-9).any() or (values > 9).any():
            st.error("Please enter values between 1/9 and 9.")
        else:
            st.session_state["pairwise_values"] = values.astype(float).tolist()
            st.rerun()

    if RESULTS is None:
        show_invalid_data_error()
        st.stop()

    ahp = RESULTS["ahp"]
    matrix = RESULTS["pair_matrix"]
    weights = RESULTS["weights"]
    n = len(CRITERIA)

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
    col2.bar_chart(weights_df.set_index("Criterion")["Percentage"], y_label="Weight (%)")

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

    st.subheader("6. Verification: Manual Method vs Exact Eigenvector")
    st.write(
        "The row-average method above is the approximation done by hand in the "
        "course. The exact AHP weights are the principal eigenvector of the "
        "pairwise matrix, calculated here with NumPy. A small difference "
        "confirms that the manual calculation is correct."
    )
    verify_df = pd.DataFrame({
        "Criterion": CRITERIA,
        "Row-Average Weight (manual)": weights,
        "Eigenvector Weight (exact)": RESULTS["eig_weights"],
        "Difference": weights - RESULTS["eig_weights"]
    })
    st.dataframe(verify_df.round(5), hide_index=True)
    v1, v2, v3 = st.columns(3)
    v1.metric("Sum of weights", f"{weights.sum():.4f}")
    v2.metric("λmax (manual)", f"{ahp['lambda_max']:.4f}")
    v3.metric("λmax (eigenvalue)", f"{RESULTS['eig_lambda']:.4f}")

    st.subheader("7. AHP Ranking of the Alternatives")
    st.write(
        "AHP is applied to the full hierarchy: each alternative receives a "
        "local priority under every criterion, and these are combined with "
        "the criteria weights."
    )
    st.latex(
        r"\text{Benefit: } p_{ij} = \frac{x_{ij}}{\sum_k x_{kj}} \qquad "
        r"\text{Cost: } p_{ij} = \frac{1/x_{ij}}{\sum_k 1/x_{kj}} \qquad "
        r"\text{Score}_i = \sum_j w_j\, p_{ij}"
    )

    names = RESULTS["names"]
    local_df = pd.DataFrame(RESULTS["local"], index=names, columns=CRITERIA)
    st.markdown("**Local priorities (each column sums to 1)**")
    st.dataframe(local_df.round(4))

    with st.expander("Why is this AHP? Show the pairwise matrix for one criterion"):
        chosen = st.selectbox("Criterion", CRITERIA)
        j = CRITERIA.index(chosen)
        column = RESULTS["X"][:, j]
        if IS_BENEFIT[j]:
            alt_matrix = column[:, None] / column[None, :]
        else:
            alt_matrix = column[None, :] / column[:, None]
        st.write(
            f"Comparing the alternatives on **{chosen}** by the ratio of their "
            "data values gives the pairwise matrix below. It is perfectly "
            "consistent (CR = 0), so its eigenvector is exactly the local "
            "priority column shown above."
        )
        st.dataframe(pd.DataFrame(alt_matrix, index=names, columns=names).round(4))
        alt_weights, _ = ahp_eigenvector_weights(alt_matrix)
        st.dataframe(
            pd.DataFrame({
                "Alternative": names,
                "Eigenvector": alt_weights,
                "Local priority": RESULTS["local"][:, j]
            }).round(4),
            hide_index=True
        )

    st.markdown("**Weighted contributions (w × p) and global AHP score**")
    contrib_df = pd.DataFrame(RESULTS["local"] * weights, index=names, columns=CRITERIA)
    contrib_df["AHP Score"] = RESULTS["ahp_scores"]
    contrib_df["AHP Rank"] = RESULTS["ahp_rank"]
    st.dataframe(contrib_df.sort_values("AHP Rank").round(4))

    ahp_best = names[int(np.argmax(RESULTS["ahp_scores"]))]
    st.success(f"AHP recommends: **{ahp_best}**")

    st.bar_chart(
        pd.Series(RESULTS["ahp_scores"], index=names, name="AHP Score").sort_values(ascending=False),
        y_label="AHP global score"
    )


elif page == "C2. TOPSIS Analysis":
    st.title("C2. TOPSIS - Location Ranking")

    st.write(
        "TOPSIS ranks the alternative locations using the criteria weights "
        "calculated by AHP. Change the data in **B. Data Input** or the "
        "comparisons in **C1. AHP Analysis** and press **Calculate** to "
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
    st.dataframe(pd.DataFrame(tp["weighted"], index=names, columns=CRITERIA).round(4))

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
    st.title("Comparison Between AHP and TOPSIS")

    if RESULTS is None:
        show_invalid_data_error()
        st.stop()

    names = RESULTS["names"]
    n_alt = len(names)

    st.subheader("1. Side-by-side Rankings")
    compare_df = pd.DataFrame({
        "Alternative": names,
        "AHP Score": RESULTS["ahp_scores"],
        "AHP Rank": RESULTS["ahp_rank"],
        "TOPSIS Closeness": RESULTS["topsis"]["closeness"],
        "TOPSIS Rank": RESULTS["topsis_rank"]
    })
    compare_df["Rank Difference"] = compare_df["AHP Rank"] - compare_df["TOPSIS Rank"]
    compare_df = compare_df.sort_values("TOPSIS Rank").reset_index(drop=True)
    st.dataframe(compare_df.round(4), hide_index=True)

    d = (RESULTS["ahp_rank"] - RESULTS["topsis_rank"]).astype(float)
    spearman = 1 - 6 * (d ** 2).sum() / (n_alt * (n_alt ** 2 - 1))

    ahp_best = names[int(np.argmin(RESULTS["ahp_rank"]))]
    topsis_best = names[int(np.argmin(RESULTS["topsis_rank"]))]

    c1, c2, c3 = st.columns(3)
    c1.metric("AHP best", ahp_best)
    c2.metric("TOPSIS best", topsis_best)
    c3.metric("Rank correlation (Spearman)", f"{spearman:.3f}")

    st.subheader("2. Charts")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**AHP global score**")
        st.bar_chart(pd.Series(RESULTS["ahp_scores"], index=names, name="AHP Score"))
    with col2:
        st.markdown("**TOPSIS closeness coefficient**")
        st.bar_chart(pd.Series(RESULTS["topsis"]["closeness"], index=names, name="TOPSIS C"))

    st.markdown("**Rank given by each method (1 = best)**")
    st.bar_chart(
        compare_df.set_index("Alternative")[["AHP Rank", "TOPSIS Rank"]],
        stack=False
    )

    st.subheader("3. Do the two methods agree?")
    same_ranking = (RESULTS["ahp_rank"] == RESULTS["topsis_rank"]).all()
    if same_ranking:
        st.success(
            "Both methods produce exactly the same ranking. The decision is "
            "robust: it does not depend on which technique is used."
        )
    elif ahp_best == topsis_best:
        st.info(
            f"Both methods choose **{ahp_best}** as the best location, but "
            "the order of some lower-ranked alternatives differs."
        )
    else:
        st.warning(
            f"The methods disagree: AHP chooses **{ahp_best}** while TOPSIS "
            f"chooses **{topsis_best}**. The reasons are explained below."
        )

    st.subheader("4. Why the results can differ")
    st.markdown("""
    Both methods use the **same data** and the **same AHP weights**, so any
    difference comes from how each method turns the data into a score:

    | Aspect | AHP | TOPSIS |
    |---|---|---|
    | Normalisation | Share of the column total (cost criteria use 1/x) | Vector normalisation x / √Σx² |
    | Treatment of cost criteria | Reciprocal 1/x, which strongly rewards very low values | Distance from the smallest value |
    | Aggregation | Linear weighted sum (fully compensatory) | Euclidean distance to ideal and anti-ideal points |
    | Reference point | None, absolute shares | Best and worst values in the current set |
    | Effect of one very weak criterion | Offset linearly by strengths elsewhere | Squared distances amplify large gaps |
    """)

    disagreements = []
    for a in range(n_alt):
        for b in range(a + 1, n_alt):
            ahp_order = np.sign(RESULTS["ahp_scores"][a] - RESULTS["ahp_scores"][b])
            topsis_order = np.sign(RESULTS["topsis"]["closeness"][a] - RESULTS["topsis"]["closeness"][b])
            if ahp_order != 0 and topsis_order != 0 and ahp_order != topsis_order:
                disagreements.append((a, b) if ahp_order > 0 else (b, a))

    if disagreements:
        st.markdown("**Pairs ranked in opposite order by the two methods:**")
        weights = RESULTS["weights"]
        ahp_contrib = RESULTS["local"] * weights
        tp = RESULTS["topsis"]
        gap_best = (tp["weighted"] - tp["ideal_best"]) ** 2

        for a, b in disagreements:
            name_a, name_b = names[a], names[b]
            ahp_gap = ahp_contrib[a] - ahp_contrib[b]
            topsis_gap = gap_best[a] - gap_best[b]
            ahp_reason = CRITERIA[int(np.argmax(ahp_gap))]
            topsis_reason = CRITERIA[int(np.argmax(topsis_gap))]

            st.markdown(
                f"- AHP ranks **{name_a}** above **{name_b}**, but TOPSIS ranks "
                f"**{name_b}** higher. In AHP, {name_a}'s biggest advantage comes "
                f"from **{ahp_reason}** ({format_value(CRITERIA_COLUMNS[CRITERIA.index(ahp_reason)], RESULTS['X'][a, CRITERIA.index(ahp_reason)])} vs "
                f"{format_value(CRITERIA_COLUMNS[CRITERIA.index(ahp_reason)], RESULTS['X'][b, CRITERIA.index(ahp_reason)])}). "
                f"In TOPSIS, {name_a} is pushed furthest from the ideal on "
                f"**{topsis_reason}** ({format_value(CRITERIA_COLUMNS[CRITERIA.index(topsis_reason)], RESULTS['X'][a, CRITERIA.index(topsis_reason)])} vs "
                f"{format_value(CRITERIA_COLUMNS[CRITERIA.index(topsis_reason)], RESULTS['X'][b, CRITERIA.index(topsis_reason)])}), "
                "and the squared distance penalises that gap more than AHP's linear sum does."
            )

        with st.expander("Per-criterion detail for the alternatives involved"):
            involved = sorted({i for pair in disagreements for i in pair})
            st.markdown("**AHP weighted contribution (higher is better)**")
            st.dataframe(
                pd.DataFrame(ahp_contrib[involved], index=[names[i] for i in involved], columns=CRITERIA).round(4)
            )
            st.markdown("**TOPSIS squared distance to ideal best (lower is better)**")
            st.dataframe(
                pd.DataFrame(gap_best[involved], index=[names[i] for i in involved], columns=CRITERIA).round(6)
            )
    else:
        st.markdown(
            "With the current inputs no pair of alternatives is ranked in opposite "
            "order, so the differences in normalisation and aggregation above are "
            "not large enough to change the decision. Try changing the data or "
            "the pairwise comparisons to see when the methods start to disagree."
        )

    st.subheader("5. Roles of the two techniques")
    roles_df = pd.DataFrame({
        "Aspect": ["Main purpose", "Input", "Output", "Role in our project", "Main advantage", "Main weakness"],
        "AHP": [
            "Weight criteria and rank alternatives",
            "Pairwise comparison matrix + decision matrix",
            "Criteria weights and AHP scores",
            "Provides the weights and a first ranking",
            "Captures decision-maker preferences; consistency check",
            "Subjective judgements; rank reversal possible"
        ],
        "TOPSIS": [
            "Rank available alternatives",
            "Decision matrix and criteria weights",
            "Closeness coefficients and ranking",
            "Provides a second ranking using AHP weights",
            "Simple; considers both best and worst solutions",
            "Needs weights from elsewhere; sensitive to normalisation"
        ]
    })
    st.dataframe(roles_df, hide_index=True)


elif page == "D. Final Recommendation":
    st.title("D. Results & Final Recommendation")

    if RESULTS is None:
        show_invalid_data_error()
        st.stop()

    summary = RESULTS["summary"]
    names = RESULTS["names"]
    X = RESULTS["X"]
    weights = RESULTS["weights"]

    best_name = summary.iloc[0]["Alternative"]
    best_idx = names.index(best_name)
    ahp_agrees = RESULTS["ahp_rank"][best_idx] == 1
    topsis_agrees = RESULTS["topsis_rank"][best_idx] == 1

    st.success(f"🏆 Recommended location: **{best_name}**")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recommended", best_name)
    c2.metric("AHP Rank", int(RESULTS["ahp_rank"][best_idx]))
    c3.metric("TOPSIS Rank", int(RESULTS["topsis_rank"][best_idx]))
    c4.metric("TOPSIS Closeness", f"{RESULTS['topsis']['closeness'][best_idx]:.4f}")

    st.subheader("Complete Ranking of Alternatives")
    st.caption(
        "Final rank = best average of the AHP rank and the TOPSIS rank; "
        "ties are broken by the TOPSIS closeness coefficient."
    )
    st.dataframe(summary.round(4), hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**TOPSIS closeness coefficient**")
        st.bar_chart(summary.set_index("Alternative")["TOPSIS Closeness"])
    with col2:
        st.markdown("**AHP global score**")
        st.bar_chart(summary.set_index("Alternative")["AHP Score"])

    st.subheader(f"Why {best_name}?")

    positions = criterion_positions(X, best_idx)
    order = np.argsort(-weights)
    strengths, weaknesses = [], []
    for j in order:
        text = (
            f"**{CRITERIA[j]}** (weight {weights[j] * 100:.1f}%): "
            f"{format_value(CRITERIA_COLUMNS[j], X[best_idx, j])}, "
            f"position {positions[j]} of {len(names)}"
        )
        if positions[j] <= (len(names) + 1) // 2:
            strengths.append(text)
        else:
            weaknesses.append(text)

    if ahp_agrees and topsis_agrees:
        agreement = "Both AHP and TOPSIS rank it first, so the recommendation does not depend on the technique used."
    elif topsis_agrees:
        agreement = "TOPSIS ranks it first and AHP ranks it close behind, giving it the best combined position."
    elif ahp_agrees:
        agreement = "AHP ranks it first and TOPSIS ranks it close behind, giving it the best combined position."
    else:
        agreement = "Neither method ranks it first on its own, but it has the best average position across both."

    st.write(agreement)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Strengths** (upper half of the alternatives)")
        st.markdown("\n".join(f"- {s}" for s in strengths) or "- None")
    with col2:
        st.markdown("**Weaknesses** (lower half)")
        st.markdown("\n".join(f"- {w}" for w in weaknesses) or "- None")

    if len(summary) > 1:
        runner_up = summary.iloc[1]["Alternative"]
        runner_idx = names.index(runner_up)
        margin = RESULTS["topsis"]["closeness"][best_idx] - RESULTS["topsis"]["closeness"][runner_idx]
        st.markdown(
            f"The runner-up is **{runner_up}**. The TOPSIS closeness margin between "
            f"them is **{margin:.4f}**"
            + (
                ", which is small; a modest change in the weights or data "
                "could change the decision, so management should double-check "
                "the inputs for these two locations." if abs(margin) < 0.05 else
                ", which shows a clear lead for the recommended location."
            )
        )

    st.info(
        "This recommendation is based on hypothetical educational data, "
        f"not actual {st.session_state['company_name']} business data."
    )


elif page == "Limitations and Conclusion":
    st.title("Limitations and Conclusion")

    st.subheader("Project Limitations")
    st.markdown("""
    - The numerical data are hypothetical and not real company data.
    - The results depend on the decision-maker's judgements in AHP.
    - Changes in criteria weights may affect the final ranking.
    - AHP and TOPSIS normalise data differently, so they can rank close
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

    AHP is used to calculate the importance of the decision criteria and to
    produce a first ranking of the locations, while TOPSIS produces a second
    ranking based on each location's distance to the ideal and worst
    solutions. Comparing the two rankings shows how robust the decision is.{final_text}

    By combining both techniques, the system provides a structured,
    transparent and interactive approach to selecting the most suitable location.
    """)

    st.info(
        "The final recommendation is based on hypothetical educational data "
        f"and should not be considered an actual {company} expansion decision."
    )
