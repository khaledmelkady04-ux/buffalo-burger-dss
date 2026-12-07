# Buffalo Burger DSS

A Decision Support System that helps choose the best location for a new
Buffalo Burger branch in Alexandria. Built with Python and Streamlit as a
university DSS course project.

## How it works

1. **Define the problem**: company, problem and the candidate locations.
2. **Enter the data**: rent, accessibility, expected customers, setup time and
   competition for each location (or press **Auto fill** for example data).
3. **Set your priorities**: compare the criteria in pairs. **AHP** turns these
   comparisons into criteria weights and checks their consistency.
4. **See the results**: two ranking techniques are applied to the same problem
   using the AHP weights:
   - **Decision Matrix**: weighted sum of normalised scores.
   - **TOPSIS**: closeness to the ideal and distance from the worst solution.

   The two rankings are compared and a final location is recommended.

Every calculation step, its formulas and verification checks are shown on the
"Learn more" pages.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Note

All numbers are hypothetical and used for educational purposes only. This is
not an official Buffalo Burger product, and the recommendation is not a real
Buffalo Burger business decision.
