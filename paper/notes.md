# Neural Networks version: argument sheet and outline (draft for approval)

Target: Neural Networks (Elsevier), `elsarticle` `[3p,10pt,sort&compress]`, `elsarticle-num`.
Alternatives if it is rejected: TNNLS, JMLR. Not Knowledge-Based Systems (RoAS is under review there).
Source: `main_v2.tex` (TMLR draft). New file: `main.tex` + `main.bib` + `highlights.tex`.
Numbers: only `\res...` macros from `scripts/make_tables.py` and the generated `tables/`.

## Argument sheet

- **Problem.** A dense language model stores facts, carries out procedures such as arithmetic,
  and writes prose and code with one set of weights, although each data type calls for different
  training. Facts must be updatable, arithmetic must extend beyond the lengths seen in training,
  and prose and code need broad pretraining.
- **Gap.** Earlier modular systems (BTM, c-BTM, DEMix, BTX) split by domain under one training
  regime and do not accept experts that are not trained at all. Token-level collaboration methods
  (Co-LLM, proxy-tuning) combine two trained models and do not separate routing from ensembling.
- **Contribution.** A per-token gate trained without routing labels over heterogeneous frozen
  experts: networks trained from scratch, pretrained models, and compiled transformers whose
  weights are written by hand. Experts can abstain through the null atom, exact experts can veto
  tokens, and a two-level form lets an exact expert's weight depend only on its own confidence.
- **Claims and evidence.**
  - H1 (specialization, at matched compute):
    - from scratch at 5e16: Tables types and mixed;
    - across scale (5e16, 5e17, 5e18 on corpus v2): the scale table and figure;
    - against compute-matched Branch-Train-MiX: the BTX table.
  - H2 (modularity):
    - fact update from scratch;
    - a circuit added to a frozen pretrained gate;
    - a pretrained expert replaced under the frozen gate.
  - Exactness: compiled experts are exact at every length tested, also inside text, where a
    calculator-calling model is not. GSM8K with 1.5B experts gains a small but non-zero
    improvement and loses no items.
  - Routing versus ensembling with pretrained experts: most of the gain is ensembling.
- **Purpose of each experiment.**
  1. The compiled experts are correct by themselves.
  2. The from-scratch study gives full control at one scale.
  3. The scale study and BTX show whether the result survives compute and the strongest prior
     baseline.
  4. The pretrained experts give realism.
  5. GSM8K is a standard generation benchmark.
  6. The ablations justify each design choice.
- **Limitations.**
  - Models up to 636M parameters trained from scratch, and 1.5B pretrained, from one family.
  - Synthetic facts and arithmetic.
  - Mixed-text formats of our own design.
  - Single seeds at the larger scale points.
  - Inference cost: E experts per token.
  - Vetoes assume that stated arithmetic is correct.
  - The gate's calibration on unmixed biographies at 5e17.

## What changes from the TMLR draft

1. **New material:**
   - the scale study (5e16, 5e17, 5e18; S1–S4 and check F);
   - the BTX baseline (B1–B4);
   - GSM8K accuracy with 1.5B experts (Q1–Q3);
   - the facts-routing diagnostic, which explains the gate's facts loss at 5e17.
   Related work no longer says "we do not reimplement BTX". The limitation "no standard
   benchmarks" becomes "GSM8K only".
2. **House style:**
   - STIX Two fonts, line numbers and numbered citations;
   - CamelCase labels (`sec:Introduction`);
   - one source line per paragraph;
   - no bold in prose (the system names in the itemized lists become `\emph` or plain text);
   - sentences of at most 30 words;
   - few inline relations;
   - American spelling (generalization, memorized), instead of the British spelling of the
     TMLR draft.
3. **Figures:** the gate diagram becomes a standalone TikZ file, `Figures/Gate.tex`. A new
   gnuplot figure shows the mixed-text margins against compute, using `Figures/ScaleMargins.plt`
   and CSV data written by `make_tables.py`.
4. **Back matter for Elsevier:**
   - declaration of competing interest;
   - declaration of generative AI use, adapted from "Use of AI tools";
   - data availability;
   - Highlights in `highlights.tex`;
   - no CRediT statement (single author).

## Proposed outline

1. **Introduction.**
   - The three data types and why one network suits them poorly.
   - The idea: separate experts plus a label-free gate in output space, so an expert can even
     be compiled.
   - H1 and H2.
   - The three settings.
   - The pre-registration practice.
   - 4 contributions: the gate; compiled experts; the from-scratch study with scale and BTX;
     pretrained experts with GSM8K.
2. **Related work.** Separately trained experts (BTX now compared); token-level collaboration;
   tools as output elements; compiled transformers; arithmetic in LMs; editing and unlearning.
3. **Method.**
   - Experts and the null atom.
   - The probability mixture and the remark on exact experts.
   - Vetoes.
   - The gate equation.
   - The two-level gate.
   - Calls between experts.
   - Fig. Gate.
4. **Compiled experts.** The short version, with the correctness and length tables. The
   constructions go in Appendix A.
5. **Experts trained from scratch** (5e16, corpus v1: the controlled study).
   - 5.1 Setup.
   - 5.2 Per-type results.
   - 5.3 Mixed text and context exposure.
   - 5.4 A compiled expert under the gate, with the calculator baseline and false triggers.
   - 5.5 Adding facts.
6. **Scale and a Branch-Train-MiX baseline** (new; corpus v2 with 600 or 6,000 biographies per
   person).
   - 6.1 Setup: corpus v2, the three points, model sizes, the budget formula, and what grows at
     5e18.
   - 6.2 Results across scale: the scale table plus the margins figure. The S1 margins shrink
     from 5e16 to 5e17, and 5e18 decides the trend. The S2 margins grow. Recall stays two to
     eight times higher than mono_s.
   - 6.3 Branch-Train-MiX at matched compute: the gate wins on mixed text by 0.10–0.21 nats.
     BTX wins on plain biographies at 5e17 (the calibration diagnostic). btx10 is limited by
     its data.
7. **Pretrained experts that share a tokenizer.**
   - 7.1 Setup.
   - 7.2 Prose and code.
   - 7.3 Adding a math expert (the contamination failure, then the clean run).
   - 7.4 An exact expert under the frozen gate.
   - 7.5 Replacing an expert.
   - 7.6 GSM8K accuracy with 1.5B experts (new).
8. **Ablations and cost.**
9. **Discussion and limitations.** Updated for scale, BTX and GSM8K.
10. **Conclusions** (new, short; the journal expects one).

Back matter, then Appendix A (construction of the compiled experts) and Appendix B (size and
cost).

## Decisions (2026-12-02)

- **Section 5:** kept in full. Only the false-trigger analysis moved to Appendix C; Section 5.4
  keeps a short summary.
- **Title:** follows the content, now including the compute range: "Different data, different
  experts: label-free token-level gating of trained, pretrained and compiled experts from 5e16 to
  5e18 training FLOPs". Keep the title in `highlights.tex` the same.
- **18f numbers:** `\providecommand` placeholders in the preamble print `[18f]` until
  `results/track_c/*sc18f*` exist and `make_tables.py` runs. The scale and BTX tables and
  `Figures/ScaleMargins.csv` then gain the 5e18 column on their own. The `\todo`s in Sections
  6.2, 6.3, 9 and 10 still need the trend written by hand.
