# Verification Report (iteration 11, hardening)

The gym was rebuilt in this iteration; see `HARDENING.md` for the full account.

- Reference (`rscore`, R-SCoRe at the paper's width rule, 60k iterations) on the hidden test:
  day 88.4 / 90.3 / 90.6, night 79.1 / 85.9 / 86.6 (% within 0.25 m/2 deg, 0.5 m/5 deg, 5 m/10 deg);
  GLACE-style baseline 52.5 / 60.0 / 63.4 and 35.3 / 48.8 / 55.9 at the same 4 MB budget.
- Ablations go in the paper's direction at night (covisibility augmentation, depth-adjusted loss,
  multiple hypotheses, covisibility-learned codes).
- Brute-force explicit maps at the budget rank below the reference (paired −8 to −15 points).
- A genuinely better variant (descriptor-perturbation augmentation) beats the reference beyond the
  reseed noise on two seeds; weaker variants and adversarial maps score below it.
- `python validate.py --compare` passes.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Key limitation: synthetic data only (no Aachen / Hyundai pipeline); see HARDENING.md section 3.
