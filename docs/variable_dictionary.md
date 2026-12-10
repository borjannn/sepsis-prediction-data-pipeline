# Variable dictionary (DRAFT: clinical column to be reviewed by the team)

**Status.** The "Expected change" column is a hedged clinical draft written without clinician
review; it must be checked before it is cited in the paper. "Observed" is data, copied from the
34-row onset summary in `notebooks/02_eda.ipynb`, section 8 (cell "onset_summary"), computed on
export `v1_20261119`, **random-scheme train patients only** (`meta_split_random == "train"`),
fixed cohort of septic patients with `T_i >= 12` (so every hour in -6..0 comes from the same patients).

**How to read the columns.**
- *Normal range*: `normal_low`–`normal_high` from `dbt/sepsis_dw/seeds/variable_catalog.csv` (blank = not defined).
- *% hours observed A / B*: share of patient-hours where the variable was measured that hour
  (100 minus the missingness table in notebook section 4), per hospital.
- *Observed*: unweighted mean over the seven hourly gaps `rel` -6..0 (first positive label = 0) of
  (septic mean minus matched non-septic mean at the same `ICULOS`) of the carried-forward `_last`
  value, in the variable's unit, then `z` = that gap divided by the pooled standard deviation over
  all random-train rows. `~0` means `|z| < 0.05`. Direction is up/down for `z` beyond that.
- *Obs. hours*: septic patient-hours with a non-null `_last` in that window. Small counts
  (direct bilirubin, EtCO2, troponin, fibrinogen) make the estimate noisy.
- *Agreement*: ✓ expected and observed direction match; ✗ they differ (including "expected a
  change, observed ~0"); – no expectation drafted.

**Caveats.**
- The baseline is matched on `ICULOS` only (not hospital or unit), is thin at late hours
  (non-septic stays rarely exceed 60 h), and for labs it is conditioned on the lab having been
  measured, which happens when clinicians are worried (the non-septic lactate baseline is 2.340
  mmol/L over `rel` -6..0, printed in notebook section 8, above the 0.5-2 normal range). The ✗ rows for lactate, creatinine, platelets and PTT may
  therefore reflect baseline selection rather than clinical disagreement.
- Robustness (notebook section 8, robustness table): keeping only onsets at ICULOS <= 48, 14 of 34 directions change; lactate flat, creatinine up, platelets flat, PTT up in that subset. The Observed column below stays from the main table.
- ✓/✗ is a sign match only, not significance-tested: a gap with |z| around 0.06 is within noise.
- The gap is a level difference, not a within-patient change: septic patients already differ from
  the baseline 12 h before onset (the printed z gaps for `rel` -12..-7 match those for -6..0 for
  most plotted variables). The cohort is complete only from `rel` -12 (n = 1,350 patients); at
  `rel` -48 it has thinned to 738, a longer-stay subset, so nothing is claimed for earlier hours.
  Values are carried forward.

| Variable | Category | Normal range | % hours observed A / B | Expected change before sepsis (draft) | Observed septic - baseline (gap, z) | Obs. hours | Agree |
|---|---|---|---|---|---|---|---|
| Heart rate (`hr`, beats/min) | vital | 60–100 | 92.3 / 87.9 | ↑: tachycardia, compensating for vasodilation and fever | ↑ (+4.83, z=+0.28) | 9,328 | ✓ |
| Mean arterial pressure (`map`, mmHg) | vital | 70–105 | 89.8 / 85.2 | ↓: vasodilation (septic shock) lowers mean arterial pressure | ↓ (-3.69, z=-0.23) | 9,285 | ✓ |
| Pulse oximetry (SpO2) (`o2sat`, %) | vital | 95–100 | 88.0 / 85.9 | ↓: impaired gas exchange (lung injury, shock) | ~0 (+0.01, z=+0.00) | 9,305 | ✗ |
| Systolic blood pressure (`sbp`, mmHg) | vital | 90–140 | 84.8 / 86.1 | ↓: vasodilation and capillary leak lower blood pressure | ↓ (-2.4, z=-0.10) | 8,750 | ✓ |
| Respiration rate (`resp`, breaths/min) | vital | 12–20 | 90.2 / 78.9 | ↑: tachypnoea from acidosis and lung involvement | ↑ (+1.15, z=+0.23) | 9,080 | ✓ |
| Diastolic blood pressure (`dbp`, mmHg) | vital | 60–90 | 51.9 / 86.0 | ↓: vasodilation lowers diastolic pressure most | ↓ (-3.25, z=-0.23) | 7,476 | ✓ |
| Temperature (`temp`, deg C) | vital | 36–38 | 33.8 / 33.9 | none: fever or hypothermia both occur; no consistent expected change | ↑ (+0.243, z=+0.34) | 9,218 | – |
| Serum glucose (`glucose`, mg/dL) | lab | 70–140 | 12.2 / 22.2 | none: stress hyperglycaemia or hypoglycaemia; no consistent expected change | ↑ (+2.66, z=+0.06) | 9,251 | – |
| Potassium (`potassium`, mmol/L) | lab | 3.5–5 | 10.9 / 7.7 | none: no consistent expected change | ~0 (-0.004, z=-0.01) | 9,073 | – |
| Hematocrit (`hct`, %) | lab | 36–50 | 11.8 / 5.8 | none: no consistent expected change (dilution vs haemoconcentration) | ~0 (+0.053, z=+0.01) | 9,104 | – |
| Fraction of inspired oxygen (`fio2`, fraction) | lab | 0.21–0.4 | 14.2 / 2.2 | ↑: more oxygen supplementation as gas exchange worsens (treatment marker) | ↑ (+0.032, z=+0.18) | 5,752 | ✓ |
| Hemoglobin (`hgb`, g/dL) | lab | 12–17 | 8.8 / 5.9 | none: no consistent expected change | ↑ (+0.159, z=+0.08) | 9,027 | – |
| pH (`ph`, pH) | lab | 7.35–7.45 | 11.5 / 2.2 | ↓: acidosis from hypoperfusion | ↓ (-0.004, z=-0.07) | 5,568 | ✓ |
| Blood urea nitrogen (`bun`, mg/dL) | lab | 7–20 | 8.2 / 5.5 | ↑: reduced renal perfusion, catabolism | ~0 (+0.403, z=+0.02) | 9,132 | ✗ |
| Leukocyte count (`wbc`, 10^3/uL) | lab | 4–12 | 7.5 / 5.3 | none: leukocytosis or leukopenia both occur; no consistent expected change | ↑ (+2.24, z=+0.35) | 9,041 | – |
| Magnesium (`magnesium`, mg/dL) | lab | 1.7–2.2 | 7.8 / 4.8 | none: no consistent expected change | ~0 (+0.017, z=+0.05) | 8,881 | – |
| Creatinine (`creatinine`, mg/dL) | lab | 0.6–1.2 | 6.6 / 5.5 | ↑: acute kidney injury | ↓ (-0.187, z=-0.11) | 9,110 | ✗ |
| Platelet count (`platelets`, 10^3/uL) | lab | 150–400 | 6.5 / 5.3 | ↓: consumption and DIC (SOFA coagulation component) | ↑ (+6.53, z=+0.06) | 9,015 | ✗ |
| Partial pressure of CO2 (arterial) (`paco2`, mmHg) | lab | 35–45 | 8.8 / 2.2 | ↓: compensatory hyperventilation; may rise in respiratory failure | ↓ (-0.944, z=-0.11) | 5,411 | ✓ |
| Base excess (`base_excess`, mmol/L) | lab | -2–2 | 10.4 / 0.2 | ↓: metabolic (lactic) acidosis | ~0 (-0.081, z=-0.02) | 4,136 | ✗ |
| Calcium (`calcium`, mg/dL) | lab | 8.5–10.5 | 5.0 / 5.5 | ↓: hypocalcaemia is common in sepsis (moderate confidence) | ↓ (-0.237, z=-0.24) | 8,833 | ✓ |
| Chloride (`chloride`, mmol/L) | lab | 96–106 | 8.3 / 0.6 | none: depends on fluids given; no consistent expected change | ↑ (+2.42, z=+0.43) | 6,274 | – |
| Bicarbonate (`hco3`, mmol/L) | lab | 22–28 | 8.1 / 0.2 | ↓: bicarbonate consumed buffering lactic acidosis | ↓ (-0.736, z=-0.17) | 5,668 | ✓ |
| Phosphate (`phosphate`, mg/dL) | lab | 2.5–4.5 | 5.0 / 2.9 | none: no consistent expected change (falls with refeeding, rises with kidney injury) | ↓ (-0.146, z=-0.11) | 7,973 | – |
| End-tidal carbon dioxide (`etco2`, mmHg) | vital | 35–45 | 0.0 / 7.6 | ↓: hyperventilation and reduced perfusion lower exhaled CO2 | ↓ (-3.55, z=-0.39) | 1,068 | ✓ |
| Oxygen saturation (arterial) (`sao2`, %) | lab | 95–100 | 5.0 / 1.9 | ↓: impaired oxygenation | ~0 (+0.05, z=+0.01) | 2,815 | ✗ |
| Partial thromboplastin time (`ptt`, seconds) | lab | 25–35 | 4.8 / 1.0 | ↑: coagulopathy / DIC prolongs clotting time | ↓ (-1.86, z=-0.09) | 5,611 | ✗ |
| Lactic acid (`lactate`, mmol/L) | lab | 0.5–2 | 3.4 / 1.9 | ↑: tissue hypoperfusion, anaerobic metabolism | ↓ (-0.482, z=-0.28) | 3,413 | ✗ |
| Aspartate transaminase (`ast`, IU/L) | lab | 10–40 | 1.5 / 1.8 | ↑: hepatic hypoperfusion or injury | ~0 (-4.91, z=-0.01) | 3,802 | ✗ |
| Alkaline phosphatase (`alkalinephos`, IU/L) | lab | 44–147 | 1.5 / 1.8 | none: cholestasis can raise it, effect inconsistent; no consistent expected change | ↑ (+8.48, z=+0.08) | 3,756 | – |
| Bilirubin (total) (`bilirubin_total`, mg/dL) | lab | 0.1–1.2 | 1.2 / 1.8 | ↑: liver dysfunction (SOFA liver component) | ~0 (-0.05, z=-0.01) | 3,776 | ✗ |
| Troponin I (`troponin_i`, ng/mL) | lab | 0–0.04 | 0.1 / 1.8 | ↑: septic myocardial injury | ↑ (+3.5, z=+0.16) | 1,221 | ✓ |
| Fibrinogen (`fibrinogen`, mg/dL) | lab | 200–400 | 0.8 / 0.6 | none: acute-phase rise early, fall in DIC; no consistent expected change | ~0 (+5.94, z=+0.04) | 1,537 | – |
| Bilirubin (direct) (`bilirubin_direct`, mg/dL) | lab | 0–0.3 | 0.1 / 0.2 | ↑: sepsis-related cholestasis and liver dysfunction | ↑ (+1.13, z=+0.36) | 609 | ✓ |

**Agreement summary.** Of 34 variables: 13 agree (✓), 10 disagree (✗), 11 have no drafted expectation (–).
