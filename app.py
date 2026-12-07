
import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(
    page_title="Buffalo Burger DSS",
    page_icon="🍔",
    layout="wide"
)

st.sidebar.title("🍔 Buffalo Burger DSS")

page = st.sidebar.radio(
    "Navigation",
    [
        "Company Overview",
        "Business Problem",
        "Available Locations",
        "Decision Criteria",
        "AHP Analysis",
        "TOPSIS Analysis",
        "Final Recommendation",
        "Techniques Comparison",
	"Limitations and Conclusion"
    ]
)

if page == "Company Overview":
    st.title("🍔 Buffalo Burger")
    st.subheader("Decision Support System")
    st.write("Welcome to our Decision Support System.")
    st.info(
        "This system helps select the best location "
        "for a new Buffalo Burger branch in Alexandria."
    )

elif page == "Business Problem":
    st.title("Business Problem")
    st.write("Selecting the best location for a new branch in Alexandria.")



elif page == "Available Locations":
    st.title("Available Locations")

    st.write(
        "Edit the data for the five alternative locations."
    )

    default_data = pd.DataFrame({
        "Location": [
            "Smouha",
            "Sidi Gaber",
            "Miami",
            "San Stefano",
            "Louran"
        ],
        "Cost (EGP)": [
            120000, 100000, 85000, 150000, 90000
        ],
        "Location Score": [8, 7, 6, 9, 7],
        "Expected Customers": [320, 280, 240, 350, 260],
        "Setup Time (Days)": [45, 35, 30, 60, 40],
        "Competition Risk": [7, 6, 8, 5, 4]
    })

    if "locations_data" not in st.session_state:
        st.session_state["locations_data"] = default_data

    edited_data = st.data_editor(
        st.session_state["locations_data"],
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        key="locations_editor"
    )

    st.session_state["locations_data"] = edited_data

    st.caption(
        "All numerical values are hypothetical "
        "and used for educational purposes."
    )



elif page == "Decision Criteria":
    st.title("Decision Criteria")

    st.write(
        "We use five criteria to evaluate the "
        "five alternative locations."
    )

    criteria_data = {
        "Criterion": [
            "Cost",
            "Location",
            "Performance",
            "Time",
            "Risk"
        ],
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
        "Type": [
            "Cost",
            "Benefit",
            "Benefit",
            "Cost",
            "Cost"
        ]
    }

    st.dataframe(
        criteria_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Understanding the Criteria")

    st.markdown("""
    - **Cost:** Lower rent is better.
    - **Location:** Higher accessibility is better.
    - **Performance:** More expected customers is better.
    - **Time:** Fewer setup days are better.
    - **Risk:** Lower competition risk is better.
    """)

    st.info(
        "All criteria are hypothetical assumptions "
        "for this educational project."
    )



elif page == "AHP Analysis":
    st.title("AHP - Criteria Weights")

    st.write(
        "Modify the pairwise comparisons below. "
        "The system will automatically calculate "
        "the reciprocal values and update the results."
    )

    criteria = [
        "Cost",
        "Location",
        "Performance",
        "Time",
        "Risk"
    ]

    # Default pairwise comparison values
    pairs = [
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

    st.subheader("1. Editable Pairwise Comparisons")

    st.caption(
        "Edit the importance value for each comparison. "
        "Use Saaty's scale from 1/9 to 9."
    )

    comparisons_df = pd.DataFrame({
        "Comparison": [
            f"{a} vs {b}" for a, b, value in pairs
        ],
        "Importance": [
            value for a, b, value in pairs
        ]
    })

    edited_comparisons = st.data_editor(
        comparisons_df,
        hide_index=True,
        use_container_width=True,
        num_rows="fixed",
        column_config={
            "Comparison": st.column_config.TextColumn(
                disabled=True
            ),
            "Importance": st.column_config.NumberColumn(
                min_value=1/9,
                max_value=9.0,
                step=0.001,
                format="%.3f"
            )
        },
        key="ahp_comparisons"
    )

    # Build reciprocal matrix automatically
    matrix = np.ones((5, 5))

    for i, (a, b, default_value) in enumerate(pairs):
        value = float(edited_comparisons.iloc[i]["Importance"])

        if not np.isfinite(value) or value < 1/9 or value > 9:
            st.error("Please enter values between 1/9 and 9.")
            st.stop()

        row = criteria.index(a)
        col = criteria.index(b)

        matrix[row, col] = value
        matrix[col, row] = 1 / value

    st.subheader("2. Complete Pairwise Comparison Matrix")

    matrix_df = pd.DataFrame(
        matrix,
        index=criteria,
        columns=criteria
    )

    st.dataframe(matrix_df.round(4), use_container_width=True)

    # Normalize the matrix
    normalized_matrix = matrix / matrix.sum(axis=0)

    st.subheader("3. Normalized Matrix")

    normalized_df = pd.DataFrame(
        normalized_matrix,
        index=criteria,
        columns=criteria
    )

    st.dataframe(normalized_df.round(4), use_container_width=True)

    # Calculate weights using row average
    weights = normalized_matrix.mean(axis=1)
    st.session_state["ahp_weights"] = dict(
    zip(criteria, weights.tolist())
    )

    st.subheader("4. Criteria Weights")

    weights_df = pd.DataFrame({
        "Criterion": criteria,
        "Weight": weights,
        "Percentage": weights * 100
    })

    st.dataframe(
        weights_df.round(4),
        hide_index=True,
        use_container_width=True
    )

    # Consistency calculation
    weighted_sum = matrix @ weights
    consistency_vector = weighted_sum / weights

    lambda_max = consistency_vector.mean()
    CI = (lambda_max - 5) / 4
    RI = 1.12
    CR = CI / RI

    st.subheader("5. Consistency Check")

    col1, col2, col3 = st.columns(3)

    col1.metric("Lambda Max", round(lambda_max, 4))
    col2.metric("Consistency Index", round(CI, 4))
    col3.metric("Consistency Ratio", round(CR, 4))

    if CR < 0.10:
        st.success("The comparison matrix is consistent.")
    else:
        st.warning(
            "The comparison matrix is inconsistent. "
            "Please review your comparisons."
        )




elif page == "TOPSIS Analysis":
    st.title("TOPSIS - Location Ranking")

    st.write(
        "TOPSIS ranks the alternative locations "
        "using the criteria weights calculated by AHP."
    )

    # Check if AHP weights are available
    if "ahp_weights" not in st.session_state:
        st.warning(
            "Please visit AHP Analysis first "
            "to calculate the criteria weights."
        )
        st.stop()

    # Read saved location data
    if "locations_data" not in st.session_state:
        st.warning(
            "Please visit Available Locations first."
        )
        st.stop()

    locations_df = st.session_state["locations_data"].copy()

    criteria_columns = [
        "Cost (EGP)",
        "Location Score",
        "Expected Customers",
        "Setup Time (Days)",
        "Competition Risk"
    ]

    criteria_names = [
        "Cost",
        "Location",
        "Performance",
        "Time",
        "Risk"
    ]

    # Get weights from AHP
    weights = np.array([
        st.session_state["ahp_weights"][name]
        for name in criteria_names
    ])

    # Prepare decision matrix
    decision_matrix = locations_df[
        criteria_columns
    ].astype(float).to_numpy()

    if (
        not np.isfinite(decision_matrix).all()
        or (decision_matrix < 0).any()
        or (np.linalg.norm(decision_matrix, axis=0) == 0).any()
    ):
        st.error(
            "Please enter valid non-negative values "
            "and make sure every criterion has a non-zero value."
        )
        st.stop()

    # Step 1: Vector Normalization
    normalized_matrix = (
        decision_matrix /
        np.sqrt((decision_matrix ** 2).sum(axis=0))
    )

    st.subheader("1. Normalized Decision Matrix")

    normalized_df = pd.DataFrame(
        normalized_matrix,
        index=locations_df["Location"],
        columns=criteria_names
    )

    st.dataframe(normalized_df.round(4))

    # Step 2: Weighted Normalized Matrix
    weighted_matrix = normalized_matrix * weights

    st.subheader("2. Weighted Normalized Matrix")

    weighted_df = pd.DataFrame(
        weighted_matrix,
        index=locations_df["Location"],
        columns=criteria_names
    )

    st.dataframe(weighted_df.round(4))

    # Step 3: Ideal Best and Ideal Worst
    # Cost, Time, Risk = Cost criteria
    # Location, Performance = Benefit criteria

    benefit_indices = [1, 2]
    cost_indices = [0, 3, 4]

    ideal_best = np.zeros(len(criteria_names))
    ideal_worst = np.zeros(len(criteria_names))

    ideal_best[benefit_indices] = weighted_matrix[:, benefit_indices].max(axis=0)
    ideal_worst[benefit_indices] = weighted_matrix[:, benefit_indices].min(axis=0)

    ideal_best[cost_indices] = weighted_matrix[:, cost_indices].min(axis=0)
    ideal_worst[cost_indices] = weighted_matrix[:, cost_indices].max(axis=0)

    ideal_df = pd.DataFrame(
        [ideal_best, ideal_worst],
        index=["Ideal Best (A+)", "Ideal Worst (A-)"],
        columns=criteria_names
    )

    st.subheader("3. Ideal Best and Ideal Worst")

    st.dataframe(ideal_df.round(4))

    # Step 4: Separation Measures
    distance_best = np.sqrt(
        ((weighted_matrix - ideal_best) ** 2).sum(axis=1)
    )

    distance_worst = np.sqrt(
        ((weighted_matrix - ideal_worst) ** 2).sum(axis=1)
    )

    # Step 5: Closeness Coefficient
    denominator = distance_best + distance_worst

    closeness = np.divide(
        distance_worst,
        denominator,
        out=np.zeros_like(distance_worst),
        where=denominator != 0
    )

    results_df = pd.DataFrame({
        "Location": locations_df["Location"],
        "Distance to Best (S+)": distance_best,
        "Distance to Worst (S-)": distance_worst,
        "Closeness Coefficient": closeness
    })

    results_df["Rank"] = (
        results_df["Closeness Coefficient"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    results_df = results_df.sort_values(
        "Rank"
    ).reset_index(drop=True)
    st.session_state["topsis_results"] = results_df.copy()

    st.subheader("4. TOPSIS Final Ranking")

    st.dataframe(
        results_df.round(4),
        hide_index=True,
        use_container_width=True
    )

    # Best alternative
    best_location = results_df.iloc[0]["Location"]
    best_score = results_df.iloc[0]["Closeness Coefficient"]

    st.success(
        f"Recommended Location: {best_location} "
        f"(Closeness Coefficient: {best_score:.4f})"
    )

    st.subheader("5. Location Ranking Chart")

    chart_data = results_df.set_index("Location")[
        "Closeness Coefficient"
    ]

    st.bar_chart(chart_data)



elif page == "Final Recommendation":
    st.title("Final Recommendation")

    st.write(
        "The final recommendation is based on "
        "the TOPSIS ranking using AHP criteria weights."
    )

    if "topsis_results" not in st.session_state:
        st.warning(
            "Please visit TOPSIS Analysis first "
            "to calculate the location ranking."
        )
    else:
        results = st.session_state["topsis_results"]

        best_location = results.iloc[0]["Location"]
        best_score = results.iloc[0]["Closeness Coefficient"]

        st.success(
            f"Recommended Location: {best_location}"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Best Location",
            best_location
        )

        col2.metric(
            "Closeness Coefficient",
            f"{best_score:.4f}"
        )

        st.subheader("Complete Location Ranking")

        st.dataframe(
            results,
            hide_index=True,
            use_container_width=True
        )

        st.subheader("Why this location?")

        st.write(
            f"{best_location} achieved the highest "
            "Closeness Coefficient among the five "
            "alternatives, making it the top-ranked "
            "choice according to the current criteria "
            "and AHP weights."
        )

        st.info(
            "This recommendation is based on hypothetical "
            "educational data, not actual Buffalo Burger "
            "business data."
        )


elif page == "Techniques Comparison":
    st.title("Comparison Between AHP and TOPSIS")

    st.write(
        "Both techniques contribute to the decision-making process, "
        "but they have different roles."
    )

    comparison_data = {
        "Aspect": [
            "Main Purpose",
            "Input",
            "Output",
            "Role in Our Project",
            "Main Advantage"
        ],
        "AHP": [
            "Calculate criteria importance",
            "Pairwise comparison matrix",
            "Criteria weights",
            "Determines the importance of each criterion",
            "Considers decision-maker preferences"
        ],
        "TOPSIS": [
            "Rank available alternatives",
            "Decision matrix and criteria weights",
            "Ranking of locations",
            "Selects the best branch location",
            "Compares alternatives with ideal solutions"
        ]
    }

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("How They Work Together")

    st.markdown("""
    1. **AHP:** Calculates the weights of the five decision criteria.
    2. **TOPSIS:** Uses these weights to evaluate the five locations.
    3. **Final Decision:** The location with the highest
       Closeness Coefficient is recommended.
    """)

    st.info(
        "AHP determines what matters most, while TOPSIS "
        "determines which alternative performs best."
    )


elif page == "Limitations and Conclusion":
    st.title("Limitations and Conclusion")

    st.subheader("Project Limitations")

    st.markdown("""
    - The numerical data are hypothetical and not real company data.
    - The results depend on the decision-maker's judgments in AHP.
    - Changes in criteria weights may affect the final ranking.
    - The system evaluates only five selected locations.
    - Other business factors may influence the actual decision.
    """)

    st.divider()

    st.subheader("Conclusion")

    st.write("""
    This Decision Support System helps Buffalo Burger
    evaluate potential locations for a new branch in Alexandria.

    AHP is used to calculate the importance of decision criteria,
    while TOPSIS ranks the available locations based on these weights.

    By combining both techniques, the system provides a structured
    and transparent approach to selecting the most suitable location.
    """)

    st.info(
        "The final recommendation is based on hypothetical "
        "educational data and should not be considered an actual "
        "Buffalo Burger expansion decision."
    )

