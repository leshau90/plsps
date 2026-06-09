USE PYTHON that came up with old-data local anaconda enviroment, 
any tools or pip packages should be in the version of this old-data anaconda environment
exclusively for LATEX tools use local pdflatex
if NPM related packages ever needed USE PNPM package manager instead
plscl.py — PLS-SEM Analysis Tool

Specifications Summary
======================

PROCESS OVERVIEW
----------------
1. Parses a model definition file specifying latent variables (LVs),
   indicator groups, structural paths, and indirect (mediation) hypotheses.
2. Loads a CSV dataset and computes averaged indicator scores (one per
   indicator group) from raw item-level Likert responses.
3. Runs PLS-SEM (Partial Least Squares Structural Equation Modeling) using
   the CENTROID scheme with Mode A (reflective) measurement.
4. Runs a bootstrap procedure (configurable N iterations) to obtain
   standard errors, t-statistics, and confidence intervals for all paths.
5. Computes composite reliability (CR) and average variance extracted (AVE)
   for each latent variable.
6. Calculates p-values for direct paths (from bootstrap t-stats) and
   indirect/mediation paths (delta method approximation).
7. Runs a secondary PLSPM model using individual items instead of averaged
   indicators to produce per-item outer loadings.
8. Exports all results to the output directory.


OUTPUT FILES
------------

HTML / Visual
  index.html
    Single-page interactive report with embedded SVG structural diagram,
    all statistics tables, and collapsible sections. Rendered in any browser.

  diagram.tex
    LaTeX/TikZ source for the structural model diagram. Compile with pdflatex.

Validity (Measurement Quality)
  validitas_kor_koef_per_item.xlsx
    Pearson correlation coefficient of each item against its indicator average.
    Used to assess item-level convergent validity.

  Kolerasi-semua-item.xlsx
    Full inter-item correlation matrix across all raw items with gradient styling.

  validitas_pairwise.xlsx
    Filtered correlation table: same-indicator pairs only, for checking
    within-indicator coherence.

Reliability (Internal Consistency)
  avg_alpha.xlsx
    Cronbach alpha and grand mean for each indicator group and each LV group.

  sebaran.xlsx
    Distribution of Likert-scale responses (counts and percentages for
    values 1–5) per indicator group and LV group, with averages.

  grouping_cronbach_alpha.xlsx
    Multi-level summary table combining item-level, indicator-level, and
    LV-level statistics (response distribution, average, Cronbach alpha).

PLSPM Structural Results
  loading_outer_model.xlsx
    Weight, loading, communality, and redundancy of each averaged indicator.

  crossloadings.xlsx
    Loading of each indicator on all LVs. Discriminant validity check:
    each indicator should load highest on its own LV.

  unidimensionality.xlsx
    Mode, number of MVs, Cronbach alpha, Dillon-Goldstein rho, and 1st/2nd
    eigenvalues per LV. Assesses reflective construct dimensionality.

  inner_model_t_stat_.xlsx
    Raw inner model output with high-precision t-statistics.

  r2_tipe_inner_model.xlsx
    R-squared, adjusted R-squared, block communality, mean redundancy,
    and AVE per LV. Classifies each LV as exogenous or endogenous.

  effects_direct_indirect.xlsx
    Direct, indirect, and total effects between all LV pairs.

  koefisien_relasi.xlsx
    Path coefficient matrix (structural model coefficients).

  composite_reliability_ave.xlsx
    Composite reliability (CR) and average variance extracted (AVE) per LV.
    Thresholds: CR > 0.70, AVE > 0.50 for acceptable convergent validity.

Bootstrap Results
  bootstrap_loading.xlsx
    Bootstrap statistics (mean, SE, percentiles, t-stat) for outer loadings.

  per_item_outer_loading.xlsx
    Outer loadings from the per-item model (individual items, not averaged).

Summary / Text Results
  goodness_of_fit.txt
    Overall Goodness of Fit index and Q-squared (predictive relevance).

  p_value.csv
    Inner model output in CSV format (direct structural path statistics).

  p_value_no_indirect.xlsx
    Same as above in Excel format.

  plspm_results.csv
    Tabular summary of all direct and indirect effects: estimate, t-stat,
    p-value, and 95% CI for each hypothesis path.

  plspm_results.txt
    Formatted plain-text summary of all effects including GoF and Q².

  indirection_P.txt
    Detailed breakdown of indirect/mediation effects: individual path
    estimates, t-statistics, p-values, total indirect, and total effects
    with confidence intervals.

  specs.txt
    This file. Describes the tool's operations and output types.


SIGNIFICANCE LEVELS
-------------------
  ***  p < 0.001
  **   p < 0.01
  *    p < 0.05
  ns   not significant (p >= 0.05)


index.html INTERACTIVE FEATURES (added post-generation)
--------------------------------------------------------
Both output/index.html and the generator in plscl.py are kept in sync.

Diagram container
  - Resizable in all directions via CSS resize:both; default height fills
    the viewport (calc(100vh - 180px)), width 100% of card.
  - "Fit Viewport Width" button expands container to full browser width;
    toggles back on second click.
  - "Reset Size" button restores default dimensions.
  - SVG uses viewBox so content scales correctly at any container size.
  - svgPt() uses svg.viewBox.baseVal for accurate drag coordinates.

Diagram — grouped drag (tether)
  - Default: dragging an LV circle moves all its indicator boxes with it,
    preserving their relative offsets (groupOffsets snapshot on mousedown).
  - Each LV circle has a small lock badge (🔒 blue = grouped, 🔓 grey = free).
    Click the badge to toggle per-LV; badge mousedown stops drag propagation.
  - Works on mouse and touch events.
  - Info panel reports current lock state when node is clicked.

Diagram — arrow hover tooltips
  - Every arrow has an invisible wide hit-area (transparent stroke-width 14/12)
    stacked below the visible line; visible lines have pointer-events:none.
  - Hovering shows a fixed-position popup (id="line-tip") near cursor.
  - Popup content by edge type:
      direct path    — hypothesis, from→to, coefficient, t-stat, p-value,
                       significance, 95% CI
      indirect path  — hypothesis, full chain A→B→C, estimate, t-stat,
                       p-value, significance
      indicator arrow — LV→indicator, full label, loading, weight,
                        communality, redundancy
  - Popup auto-flips left of cursor if near viewport right/bottom edge.

Tables (all 11 tables in the report)
  - "📋 Copy table" button above each table: copies tab-separated text to
    clipboard (pastes with columns intact into Excel / Word / LibreOffice).
    Falls back to execCommand for older browsers. Flashes green on success.
  - "⬇ Download CSV" button: generates RFC-4180 CSV with UTF-8 BOM
    (ensures correct encoding when opened in Excel), triggers download.
    Filename derived from the nearest section heading.
  - Buttons are auto-injected at DOMContentLoaded; no per-table HTML edits.
