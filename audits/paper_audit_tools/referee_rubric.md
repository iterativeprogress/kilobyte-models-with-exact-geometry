# Top-Venue Peer Referee, Clarity & Visual-QA Rubric

This rubric governs Round 1 (`ap-r1-referee`) and Round 2 closure verification (`ap-r2-paper`) for the paper under `/Users/gavin/Desktop/deducing/paper/`.

**User Mandate (non-negotiable):**
1. **Zero mistakes** — mathematically, empirically, typographically, visually, and citationally.
2. **Clear step-by-step narrative** — explains exactly what was done, states the breakthrough unmistakably, lays out the dialed-in model architecture, and articulates its concrete importance and impact.
3. **Accessible academic language** — rigorous and publication-grade, never unreachable; intuition precedes formalism; zero jargon walls.
4. **Crisp figures and schematics** — vector-quality diagrams, plots, and model architecture images with zero clutter, clipping, or ambiguity.

---

## 0. Overall Gate Decision Matrix

| Verdict | Criteria |
| --- | --- |
| **ACCEPT (Zero-Mistake Sign-Off)** | `0` `[BLOCKER]`, `0` `[MAJOR]`, `0` `[MINOR]` unaddressed defects; `check_latex_log_and_style.py` exits `0`; every PDF page visually inspected and clean. |
| **MINOR REVISION** | `0` `[BLOCKER]`, `0` `[MAJOR]`, `>= 1` `[MINOR]` polish item (e.g., phrasing tightening, spacing tweak, minor caption clarification). |
| **MAJOR REVISION** | `0` `[BLOCKER]`, `>= 1` `[MAJOR]` issue (e.g., unclear breakthrough explanation, missing ablation context, unreachable jargon wall, cramped figure label, overclaim wording). |
| **BLOCK / REJECT** | `>= 1` `[BLOCKER]` issue (e.g., incorrect equation/number, broken ref/cite, unverified claim, LaTeX error, overfull `\hbox > 2.0pt`, missing/illegible architecture schematic, fabricated or mismatched Lean/experiment claim, ungrounded SOTA assertion). |

**Round 1 → Round 2 Rule:** Even `[MINOR]` items must be logged with concrete fixes and either resolved or explicitly justified before Round 2 sign-off.

---

## (a) Mathematical Rigor & Step-by-Step Clarity Checklist

Verify every item against `paper/main.tex` AND the rendered `paper/main.pdf`:

- [ ] **A1. Narrative Arc Completeness:** Paper follows a clean, unmistakable progression:
  1. **Abstract** — concise problem, step-by-step approach, core breakthrough, headline audited numbers, formal verification scope, and concrete impact.
  2. **Motivation & Problem Formulation** — why existing approaches fall short, exact problem statement, and exact success criteria.
  3. **Step-by-Step Methodology** — chronological/logical walkthrough of *what was done* (every phase, design choice, and interface explicitly named and linked to a pipeline overview).
  4. **The Breakthrough** — isolated in a dedicated section or clearly signposted callout/subsection explaining *what changed*, *why it works*, and *how it differs from prior art*.
  5. **Model Architecture** — dialed-in component-by-component specification (inputs, outputs, dimensions, losses/objectives, hyperparameters, edge cases) paired with a crisp visual schematic.
  6. **Mathematical Foundations & Triple-Kernel Lean Verification** — formal definitions, lemmas/theorems, proof sketches in prose, exact scope of Lean 4 verification, and zero gap between informal text and kernel-checked statements.
  7. **Empirical Evaluation, SOTA Baselines & Ablations** — real, properly tuned baselines; controlled ablations isolating the breakthrough; out-of-distribution/stress tests where applicable.
  8. **Limitations, Scope Boundaries & Failure Modes** — explicit, honest boundary conditions.
  9. **Impact & Conclusion** — grounded scientific/practical significance and concrete next steps.
  10. **Reproducibility Appendix** — exact compute, seeds, hyperparameters, software/Lean versions, artifact layout, and theorem/figure provenance index.
- [ ] **A2. Step-by-Step Reconstructability:** A strong graduate student outside the immediate subfield could reproduce the exact pipeline from the text + appendix without guessing hidden steps or magic constants.
- [ ] **A3. Notation Hygiene:** Every symbol is defined before first use, never overloaded across sections, matches vector/matrix/scalar typography consistently, and appears in a compact notation table if symbol count exceeds ~10.
- [ ] **A4. Equation Accuracy & Derivations:** Every equation parses cleanly, dimensional/type consistency holds on both sides, signs/factors/indices match code and Lean proofs, and non-trivial algebraic leaps include at least a one-line justification or appendix derivation.
- [ ] **A5. Exact Theorem Alignment:** Every informal theorem/lemma statement in the paper matches its exact hypotheses and conclusions in `lean/**/*.lean` and `audits/TRIPLE_KERNEL_AUDIT_R1_R2.md` (no silent strengthening, no omitted preconditions, no unstated `axiom`/`sorry` bypasses).
- [ ] **A6. Proof-to-Intuition Bridge:** Each formal result is immediately preceded or followed by a 1–2 sentence plain-English explanation of *what it guarantees* and *why it matters* to the model.

---

## (b) Accessible Academic Writing Checklist

Verify clarity without sacrificing scholarly precision:

- [ ] **B1. Intuition Before Formalism:** Every major section, algorithm, and theorem opens with plain motivation ("What question are we answering?") before introducing heavy symbols or equations.
- [ ] **B2. Concrete Anchoring:** At least one worked example, running walkthrough, or concrete input-output trace grounds the breakthrough and architecture.
- [ ] **B3. Zero Jargon Walls:** No dense paragraphs stacking undefined domain terms or `>= 4` distinct acronyms in a single sentence. Specialized terms are glossed concisely on first use.
- [ ] **B4. Sentence-Length Discipline:** Flag any sentence `> 50` words (`check_latex_log_and_style.py`) and split convoluted clauses; target average sentence length `18–30` words.
- [ ] **B5. First-Use Acronym Expansion:** Every non-universal ALL-CAPS acronym is expanded at first occurrence in the abstract and again in the main text if helpful (e.g., `"state-of-the-art (SOTA)"`).
- [ ] **B6. Signposting & Transitions:** Every section starts with a crisp 1–2 sentence roadmap tying it to the preceding section and ends with a takeaway or transition.
- [ ] **B7. Precision Over Ornament:** Active, concrete verbs ("we measure", "Theorem 2 bounds", "Ablation B removes") instead of vague fillers ("it is interesting to note that", "various aspects are leverageable").
- [ ] **B8. Zero Internal / Draft Leakage:** No `TODO`, `TBD`, `FIXME`, `XXX`, `??`, stray scratch filenames, swarm/agent names, or raw temporary paths anywhere in text, captions, or appendices.

---

## (c) Honest Calibration & Evidence-Binding Checklist

Every factual assertion must trace back to an audited source:

- [ ] **C1. Empirical Number Binding:** Every number in abstract, prose, tables, captions, and figures matches `experiments/raw/*.json` and `audits/EXPERIMENT_AUDIT_R1_R2.md` to full reported precision (exact rounding, consistent significant figures, identical units).
- [ ] **C2. Statistical Completeness:** Every empirical comparison explicitly states sample size `n`, number of seeds/trials, variance estimator (`ddof=1` or exact method), uncertainty interval type (e.g., 95% Student-t CI, bootstrap CI, Wilson CI), and exact test/p-value where significance is claimed.
- [ ] **C3. Fair, Real SOTA Baselines:** Named baselines match published literature within verified tolerance; no crippled, untuned, or mis-scaled baselines inflate margins; compute/data/parameter budgets are reported side by side.
- [ ] **C4. Formal Proof Scope Honesty:** Triple-kernel Lean verification claims name the *exact* kernels/checkers and *exact* formalized claims; empirical generalizations beyond proven hypotheses are explicitly labeled as empirical, not proven.
- [ ] **C5. Overclaim & Hype Audit:** Inspect every hit flagged by `check_latex_log_and_style.py`:
  - Remove unsupported superlatives (`revolutionary`, `groundbreaking`, `paradigm shift`, `completely solves`, `proves beyond doubt`, `flawless`, `unbeatable`).
  - Quantify and cite every `orders of magnitude` claim.
  - Restrict `zero error` / `error-free` strictly to formally proved or exact algebraic/synthetic regimes, never empirical generalization.
  - Tie every `SOTA` / `state-of-the-art` claim to named baselines, citations, and a table/figure reference.
- [ ] **C6. Limitations & Negative Results:** Failures, degraded OOD regimes, overhead costs, and boundary cases are stated plainly in the Limitations section rather than buried in footnotes.
- [ ] **C7. Citation Integrity:** Every `\cite` resolves cleanly, supports the exact claim attributed to it, and has been live-verified by `ap-r1-nums` (zero hallucinated authors, venues, years, or arXiv IDs).

---

## (d) Crisp Figures, Architecture Schematic & PDF Layout Visual-QA Checklist

Inspect **EVERY** rendered PDF page image via `read_file` — never rely on logs alone!

### Figure & Schematic Standards
- [ ] **D1. Vector Resolution & Crispness:** Plots, diagrams, and architecture schematics are embedded as vector PDF/EPS/SVG (or `>= 300` DPI raster strictly when vector is infeasible, e.g., microscopy/raster heatmap). Zero blurriness, JPEG ringing, or pixelation at 200% zoom.
- [ ] **D2. Dedicated Model Architecture Schematic:** Paper contains a clean, publication-grade diagram showing the *dialed-in model architecture* end-to-end:
  - Inputs and outputs explicitly typed/shaped.
  - Every core module, connection, residual/skip path, and objective/loss clearly labeled.
  - The breakthrough component visually distinguished (consistent accent color + concise annotation).
  - Visual flow moves cleanly left-to-right or top-to-bottom with zero crossed spaghetti arrows.
- [ ] **D3. Zero Overlapping, Clipped, or Colliding Labels:** No text touches lines, bars, error caps, box borders, legends, plot ticks, or figure margins. Zero truncated axis titles or clipped superscripts/subscripts.
- [ ] **D4. Print-Scale Readability:** At final LaTeX column/page print width, axis labels, tick labels, legends, and schematic annotations are crisp and comfortably legible (minimum ~7pt internal annotations, ~8–10pt axis titles/ticks, matching body typeface family where possible).
- [ ] **D5. Okabe-Ito Colorblind Safety & Grayscale Legibility:** Series colors follow the Okabe-Ito palette (`#0072B2`, `#D55E00`, `#009E73`, `#CC79A7`, `#E69F00`, `#56B4E9`, `#F0E442`, `#000000`) AND critical comparisons are redundantly encoded via distinct marker shapes, line styles, or hatching so grayscale printing remains unambiguous. Zero rainbow/`jet` colormaps.
- [ ] **D6. Self-Contained Captions:** Every figure and table caption clearly states (1) *what is shown*, (2) *the key takeaway*, (3) *exact definitions of axes, units, colors/markers, and symbols*, and (4) *exact error bar / shaded band / sample size `n` definition* (e.g., "Mean ± 95% Student-t CI across n=5 seeds").
- [ ] **D7. Honest Axes & Error Bars:** Bar charts start at zero (unless clearly broken/log-scaled with explicit notation); shared comparisons use matched axis scales; log axes clearly tick powers of ten; no hidden outliers or truncated error bars.
- [ ] **D8. Consistent Styling Across All Figures:** Unified stroke weights, panel labels (`(a)`, `(b)`, `(c)`), font family, background whiteness, and color semantics (our method keeps the *same* accent color in every single figure!).

### Page-by-Page PDF Layout & Typesetting QA
- [ ] **D9. Compiler Cleanliness:** `0` fatal errors, `0` undefined control sequences, `0` undefined references/citations, `0` multiply-defined labels, `0` missing characters/glyphs, `0` float-too-large warnings, **`0` overfull `\hbox > 2.0pt`**.
- [ ] **D10. Embedded Fonts:** Zero Type 3 bitmap fonts and zero unembedded fonts (`pdffonts` verified).
- [ ] **D11. Float Placement & Page Balance:** No giant awkward whitespace holes; figures/tables appear close to (usually on the same page as or immediately after) their first text callout; appendix starts cleanly; final page is reasonably balanced.
- [ ] **D12. Tables:** Booktabs-style crisp rules (`\toprule`/`\midrule`/`\bottomrule`, zero cluttered vertical cages), decimal alignment, bold best *only* when statistically/empirically justified (and stated in caption), units in headers, zero overflow beyond margins.
- [ ] **D13. Margins, Headers & Page Numbers:** Consistent margins on every page, zero text bleeding into gutters/headers/footers, clean running heads, crisp clickable hyperlink styling (muted, not garish neon boxes).

---

## (e) Standardized Itemized Revision Issue Schema

Use the **exact** format below in `audits/PAPER_AUDIT_R1_REFEREE.md` so `@figures-paper-lead` can fix every item deterministically and Round 2 (`ap-r2-paper` / `r2_diff_and_patch_verifier.py`) can parse and verify **100% closure**!

### Field Definitions
- **ID:** Sequential `R1-001`, `R1-002`, ... (never reuse or renumber IDs after Round 1).
- **Severity:** Strictly one of:
  - `[BLOCKER]` — Factual/math/Lean error, broken ref/cite, missing figure, fatal LaTeX error, overfull `\hbox > 2.0pt`, ungrounded claim, illegible schematic, or missing core mandated section. Must be fixed; blocks acceptance.
  - `[MAJOR]` — Material clarity gap, jargon wall, weak intuition/breakthrough framing, missing error-bar definition, cramped/overlapping label, colorblind conflict, or mild overclaim. Must be fixed.
  - `[MINOR]` — Typo, phrasing polish, spacing adjustment, subtle alignment nudge, minor caption tightening, or optional readability enhancement. Must be fixed or explicitly deferred with rationale before sign-off.
- **Category:** `RIGOR` | `CLARITY` | `CALIBRATION` | `STRUCTURE` | `VISUAL` | `TYPESETTING` | `CITATIONS` | `REPRO`
- **Location:** Exact `file:line` AND rendered PDF `p.<page>` (e.g., `sections/method.tex:84 (p.4)` or `figures/fig1_arch.pdf (p.3)`).
- **Evidence:** Short verbatim quote or exact visual defect description (e.g., `Overfull \hbox (6.4pt too wide)` or `"y-axis label 'Latency' clips left margin"`).
- **Required Fix:** Concrete, unambiguous edit instruction specifying *what* to change and *how*.
- **R2 Verification Criterion:** Exact objective check that proves the issue is closed in Round 2 (e.g., `"check_latex_log_and_style.py shows 0 overfull > 2.0pt; visual inspection of p.4 confirms clean right margin"`).
- **Owner:** Default `@figures-paper-lead` (or specific lane if routed upstream by `@audit-paper-lead`).
- **Status Lifecycle:** `OPEN` → `FIXED` (by author with commit/diff note) → `VERIFIED_CLOSED` (independently by `ap-r2-paper`).

### Copy-Ready Markdown Table Template

```markdown
| ID | Severity | Category | Location (file:line, page) | Issue / Evidence | Required Fix | R2 Verification Criterion | Owner | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1-001 | [BLOCKER] | TYPESETTING | `main.tex:142 (p.3)` | Overfull `\hbox` (`6.4pt too wide`) on Eq. (4) | Break Eq. (4) across two lines using `aligned` environment | `check_latex_log_and_style.py` reports 0 overfull `\hbox > 2.0pt` and p.3 visually clean | `@figures-paper-lead` | OPEN |
| R1-002 | [MAJOR] | VISUAL | `figures/arch.pdf (p.4)` | Token dimension label `d=256` overlaps arrow shaft entering Gate block | Offset label `3pt` above arrow with white halo mask; re-export vector PDF | Visual inspection of p.4 at full zoom shows zero overlap and legible font | `@figures-paper-lead` | OPEN |
| R1-003 | [MINOR] | CLARITY | `sections/intro.tex:58 (p.2)` | 63-word sentence combining three clauses and undefined acronym `OOD` | Split into two sentences (`<= 30` words each); expand `out-of-distribution (OOD)` on first use | `check_latex_log_and_style.py` clears acronym and `> 50`-word sentence flags | `@figures-paper-lead` | OPEN |
```

### Detailed Per-Issue Card Format (optional expansion for complex `[BLOCKER]`/`[MAJOR]` items)

```markdown
### R1-001 `[BLOCKER]` `[TYPESETTING]` — <Short descriptive title>
- **Location:** `path/to/file.tex:line` (PDF `p.X`, Fig/Tab/Eq `#`)
- **Evidence:** <Verbatim quote, log excerpt, or visual observation>
- **Required Fix:** <Concrete step-by-step fix>
- **R2 Verification Criterion:** <Objective pass condition>
- **Owner:** `@figures-paper-lead`
- **Status:** `OPEN`
```

---

## Round 1 Audit Execution Checklist (`ap-r1-referee`)

When activated by `@audit-paper-lead`:
1. Run `python3 -B /Users/gavin/Desktop/deducing/audits/paper_audit_tools/check_latex_log_and_style.py --paper-dir /Users/gavin/Desktop/deducing/paper --out-json /tmp/ap_r1_referee_log_style.json` (remember to clean up `/tmp/ap_r1_referee_log_style.json` after summarizing into the report).
2. Read the entire `paper/main.tex` (and all `\input`/`\include` files).
3. Render and visually inspect **every single page** of `paper/main.pdf` via `read_file` (coordinate with `@audit-paper-lead` for rendered PNG paths under `/tmp/`, never leaving PNGs in the repo).
4. Evaluate sections (a), (b), (c), and (d) line by line and page by page.
5. Write `/Users/gavin/Desktop/deducing/audits/PAPER_AUDIT_R1_REFEREE.md` containing:
   - Executive verdict & summary counts (`[BLOCKER]`, `[MAJOR]`, `[MINOR]`),
   - Automated `check_latex_log_and_style.py` findings summary,
   - Section-by-section clarity & rigor review (highlighting what already works strongly AND every gap),
   - Page-by-page PDF visual-QA log (`p.1` through `p.N`),
   - Standardized itemized revision table (`R1-001` ... `R1-K`) adhering strictly to Section (e).
6. Report concisely to `@audit-paper-lead` with counts, top blockers, and path to `PAPER_AUDIT_R1_REFEREE.md`.
