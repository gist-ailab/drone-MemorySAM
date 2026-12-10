# Draft: single-pass training with an EMA self-teacher (paper model change, 2026-12-07)

Status: DRAFT, not yet in `latex/`. The built PDF still describes the old two-pass model (C2D2, commit 8564cb0).
The text below replaces Section III-G, the FuseAdapt paragraph of Section II, and the problem statement of the
Introduction once the remaining numbers arrive (MUSES / MCubeS with the EMA teacher, DINOv3-B rows).

## 0. Decisions and their sources
- user 2026-12-07 (discussion session): problem = fusion models break when a sensor fails **without being marked**;
  solution = train on sensor-specific corruption, unmarked, in **one pass**; claim = this raises accuracy and robustness.
- user 2026-12-07 (paper session): reported model = single pass **+ general EMA self-teacher**; the row without the
  teacher goes into the ablation; the EMA teacher is an adopted technique, not claimed as new; the reason for keeping it
  is decided after the MUSES / MCubeS results of 12-07 evening (option "다").
- Not allowed (no measurement): "the EMA teacher improves accuracy / robustness"; "the teacher improves RailTrack"
  (per seed -4.3 / +22.2 / -8.6, two of three seeds lower).
- Title, acronym, contribution list: open.

## 1. Facts checked against the code (train_reliadino.py at develop 7f17826)
- `TRAIN.QAF.SINGLE_PASS true`: one forward on the degraded input, every main loss on that pass (lines 849-858, 1040-1104).
- Degradation: unchanged from the two-pass model (each sensor independently with p = 0.5; one fifth of the corrupted
  sensors zero-filled; one sensor-specific operator otherwise; severity cap 0.3 / 0.6 / 1.0 from epochs 0 / 10 / 20).
  A sample keeps all four sensors intact with probability 0.5^4 = 6.25%.
- `SELF_TEACHER`: `P46.EMATeacher(core, alpha=0.996)` (line 881); the teacher sees the clean inputs of the same batch
  under no-grad (line 1066, `MATCH_PRESENCE` false).
- Gate: valid pixels where the teacher's argmax equals the label (lines 1107-1109).
- Logit term: `_qaf_kd_kl_masked` (lines 328-338), KL(teacher || student) with T = 2, scaled by T^2, averaged over gated
  pixels, weight 0.5.
- Feature term: `_qaf_feat_align` (lines 341-350), 1 - cosine similarity between the fused features before the heads
  (`fused_prehead`), on the same gated positions, weight 1.0.
- Inference: the student alone, one pass; the teacher is not used.

## 2. FuseAdapt, as read in arXiv 2610.21779 (cached text, pdftotext)
- Sec. 3.1: "unavailable sources are masked before normalization" (line 256) — the set of available sensors is given to
  the model. (Checked by the discussion session; this session read line 256 only.)
- Sec. 3.2: PMM masks a target modality and predicts its latent representation from the visible ones with a query
  predictor; target from an EMA teacher (mu = 0.999, adapters only) that takes the full-modality input; modalities kept
  independently with probability 0.5 after a full-input warm-up.
- Sec. 3.2 / App. B.1: "Full context is ... not a guarantee of superior predictions for every sample, especially when a
  present sensor is corrupted"; "Reliability-aware target weighting under sensor corruption remains future work".
- Sec. 4.4: output-logit KD 49.84, fused-feature KD 50.57, PMM 52.89 (MCubeS, mean over 15 subsets) — our two teacher
  terms have the form of their two control baselines.
- Augmentation: resize, flip, colour jitter, blur, crop (line 354); no sensor-specific corruption of a present sensor.

## 3. Related work — replaces the FuseAdapt sentences of Section II

FuseAdapt~\cite{fuseadapt2026} adapts a frozen DINOv2 backbone with modality-private low-rank adapters and trains for
missing sensors by predicting the latent representation of a masked sensor from the visible ones, with the target given
by an exponential-moving-average (EMA) teacher that sees all sensors. In this setting the model is told which sensors
are available, and a sensor is either present and intact or absent. Its authors note that a full-input teacher is not a
reliable target when a present sensor is corrupted and leave this case to future work. We study this case: a sensor
stays in the input but is switched off or degraded, and nothing tells the model which one. We adopt the EMA-teacher
setting and change what the student sees, from masked sensors to sensor-specific corruption applied without any marker.

## 4. Method — replaces Section III-G

\subsection{Single-Pass Training on Unmarked Sensor Corruption}\label{sec:m_train}
A sensor rarely announces its own failure. At test time the model receives every sensor stream, some of them switched
off or degraded, without a flag that says which. We therefore train on exactly this input (Fig.~\ref{fig:overview}).

\emph{Corrupted input.} For a training batch $(x, y)$, where $x$ collects the inputs of all sensors and $y$ is the
ground-truth label map, we build a corrupted copy $\tilde{x}$. Each sensor of each sample is corrupted independently
with probability $p=0.5$. One fifth of the corrupted sensors are removed by setting their normalized input to zero; the
others receive one operator drawn from a sensor-specific set: patch dropout and blur for every sensor, a multiplicative
gain change for RGB and depth, a colour shift for RGB, holes with a global scale change for depth, dropped and jittered
beams for LiDAR, and resolution loss for events. A curriculum raises the severity: the input is $x+c\,(\tilde{x}-x)$
with $c$ = 0.3, 0.6, and 1.0 from epochs 0, 10, and 20 onward, while removed sensors stay at zero. Gaussian and
salt-and-pepper noise are never used in training, so that the noise evaluation tests corruption that the model has not
seen. The model receives $\tilde{x}$ in the same form as a clean input: no mask, token, or label marks the corrupted
sensors.

\emph{One pass.} The model is run once per step, on $\tilde{x}$, and every loss is computed on this pass: online
hard-example cross-entropy~\cite{ohem2016} on $\ell(\tilde{x})$ together with the losses of the query head, the
auxiliary sensor heads, and the router, and two regularizers listed in Section~\ref{sec:exp}. Because the sensors are
corrupted independently, all sensors of a sample are intact in about 6\% of the samples, so the same pass also covers
the clean case.

\emph{Teacher on intact inputs.} Following the teacher--student setting used for missing
sensors~\cite{maheshwari2023m3l,fuseadapt2026}, we keep an exponential moving average $\bar{\ell}$ of the model
(decay 0.996, updated at every optimizer step). The teacher sees the intact inputs $x$ of the same batch without
gradient, and the student is pulled towards it at the output and at the fused feature $F$:
\begin{equation}
\mathcal{L}_{\mathrm{t}} = \beta\, T^2\, \mathrm{KL}\!\left(\sigma\!\left(\tfrac{\bar{\ell}(x)}{T}\right) \Big\|\,
\sigma\!\left(\tfrac{\ell(\tilde{x})}{T}\right)\right) + \gamma\,\big(1 - \cos\!\big(F(\tilde{x}), \bar{F}(x)\big)\big),
\end{equation}
with $T=2$, $\beta=0.5$, and $\gamma=1$~\cite{hinton2015kd}. Both terms are averaged over the pixels where the
teacher's prediction agrees with the label, so that the student is not pulled towards a wrong target. The teacher is
used only during training; at inference the model is run once, as trained.

TODO (after the 12-07 evening results): one sentence on why the teacher is kept, supported by a measured number, or
none if no consistent effect appears (then the paragraph stays descriptive and the ablation carries both rows).

## 5. Introduction — problem statement (replaces the paragraph that introduces C2D2)

Methods designed for missing sensors assume that the set of working sensors is known: a sensor is either present and
intact or absent, and the model is told which. Failures on a moving platform are rarely of this kind. A camera is
blinded by glare, a depth map develops holes, a LiDAR loses beams in rain, and the stream keeps arriving without any
flag. We ask whether a fusion model can be trained for this case directly, and train it on inputs in which each sensor
is independently switched off or degraded by a sensor-specific operator, with nothing that marks the affected sensor,
in a single pass.

## 6. Figure 1 (fig_c2d2.tex) — changes needed
- Remove the clean pass box and the frozen teacher box; one model box fed by the corrupted copy.
- Add the EMA teacher box (dashed, "EMA of the model") fed by the intact batch, arrows "output" and "fused feature",
  label "pixels where the teacher is correct".
- Loss line: L = L_seg(l(x~), y) + L_t.
- Keep the degradation box, the curriculum plot, and the test-time strip ("one pass, as trained").

## 7. Numbers to place (DELIVER, legal v2 @1024, batch 1, seeds 821 / 902 / 903; from the discussion note 20261207-144236)
| model | test | EMM15 test | val | EMM15 val | failure splits |
|---|---|---|---|---|---|
| no corruption training | 57.43 | – | – | – | 54.67 |
| single pass | 58.86 | 49.75 | 69.61 | 58.46 / 58.14 / – | 55.64 |
| single pass + EMA teacher (reported) | 58.78 | 49.95 | 69.79 | 58.32 | 55.24 |
- These are the discussion session's values; this session re-read the per-class test logs only (means match 59.56 /
  58.84 / 58.17 and 58.98 / 59.78 / 57.59).
- Caveat for the text: on MCubeS the single-pass clean score (57.92 / 57.92) is below the model trained without
  corruption (59.71 / 59.00); "accuracy also rises" holds on DELIVER only.

## 8. Still to measure before the tables can be filled (monitoring, NAS analysis_logs/paper_status_20261207.md)
- EMA teacher: MUSES EMM / RMM (evening 12-07), MUSES test zip + server submission (user), MCubeS (evening 12-07).
- EMA teacher DELIVER: public-benchmark NM, val RMM (tab:robust and the ablation table).
- Full test prediction dumps of the reported model (per-condition table, qualitative figures, fig:hires predictions).
- DINOv3-B rows (12-08).

---

# 9. Reframing as a controlled empirical study (user decision 2026-12-10, paper session)

This section supersedes Sections 0, 3, 4 (teacher paragraph) and 5 above where they conflict.

## 9.0 Decisions
- user 2026-12-10: "센서융합에서 중요한 건 학습 입력의 다양성이며 이를 휴리스틱한 센서 결여로도 증강시킬 수 있다 … 로 주장하는
  페이퍼로 바꿔야" → the paper becomes a controlled empirical study plus a strong baseline model.
- user 2026-12-10: the four contributions of 9.3 are confirmed ("응 그렇게 진행해주고"); "three-run mean" may be stated in the
  main text as the single exception to the no-seed-count rule (empirical-study framing, IEEE Access criterion "supported by
  the data").
- user 2026-12-10: wait for the model-structure proposal of the method session before submission. The model description
  (Section III) and every table row of "ours" stay open until that proposal is judged.
- Reported training = single pass without a teacher. EMA teacher, input-matched teacher, two-pass variants = rows of the
  comparison, not parts of the model.
- Not claimed as ours: the frozen VFM + LoRA platform, the high-resolution path (adopted from ViT-Adapter / the DINOv3
  adapter and fed with all sensors; hires_adapter.py), the EMA teacher, the severity curriculum, sensor dropout itself.
- IEEE Access fit (official pages fetched 2026-12-10 by a subagent; quotes are summariser output, re-check before citing):
  reviewer guideline "not necessarily expected to have a high level of novelty, but ... distinct from previous
  publications and technically sound"; peer-review page "must present a clear advance over the state-of-the-art"
  (context to verify). Article type: Research Article.

## 9.1 Title candidates (collision search not done)
A. What Makes Multi-Sensor Segmentation Robust to Sensor Failure? A Controlled Study on Frozen Foundation Backbones
B. Training Inputs, Not Architectures: A Controlled Study of Sensor-Failure Robustness in Multi-Sensor Semantic Segmentation
C. Simple Sensor Corruption Training Is Enough: Revisiting Robust Multi-Sensor Semantic Segmentation with Frozen Foundation Models

## 9.2 Abstract skeleton ([..] = value still to be measured or to be re-read from the raw file)
Multi-sensor semantic segmentation combines a camera with depth, event, and laser range sensors, yet the most accurate
fusion models lose much of their accuracy when a sensor fails. Methods for missing sensors add teachers, distillation
losses, or prediction modules, and are evaluated under protocols that differ from those of the accurate models. We ask
what a fusion model needs in order to stay accurate under sensor failure, and answer with a controlled study on three
benchmarks. On one model built from a frozen vision foundation backbone and known components, we vary only the training
input and the training scheme. Training on inputs in which sensors are switched off or corrupted, without marking them,
in a single pass raises the score averaged over missing-sensor subsets by [9.9] points on DELIVER and removes most of
the dependence on the dominant sensor; the same change raises the missing-sensor average of two published fusion models
from [31.5] to [45.5] and to [46.5]. Six teacher-based and two-pass variants do not improve on this single pass
consistently. The resulting model reaches [58.86] test mIoU on DELIVER (three-run mean), against 56.7 for the best
published four-sensor model, and [..] under a public missing- and noisy-sensor protocol. We also report where this
training costs accuracy with all sensors and how the model compares at equal backbone size.

## 9.3 Contributions (confirmed 2026-12-10)
1. A controlled answer to where the fragility of accurate fusion models comes from: in three architectures (DGFusion,
   CAFuser, ours) and on three benchmarks, it follows the training input rather than the fusion design.
2. The finding that simple training is enough: one pass over inputs with unmarked switched-off or corrupted sensors is
   compared, under identical conditions, with six teacher-based and two-pass variants, none of which improves on it
   consistently.
3. A strong baseline model assembled from known components on a frozen foundation backbone, with results on DELIVER,
   MUSES, and MCubeS under the standard and the public robustness protocols, including the comparison at equal backbone
   size.
4. Measurements that guide practice: the effect of corruption training on accuracy with all sensors differs between
   benchmarks, and sparse sensors add little once RGB and depth are present; code and checkpoints are released.

## 9.4 Introduction skeleton (paragraph functions)
P1 Task and why sensors fail differently (keep the current opening).
P2 Two lines of work that rarely meet: accurate fusion models (CMNeXt, CAFuser, DGFusion) and missing-sensor methods
   (MAGIC, AnySeg, RMMSS, FPT, FuseAdapt); the first collapse under failure (DGFusion 7.5 with RGB alone), the second
   add teachers / predictors and assume the set of working sensors is known.
P3 The question: what does a fusion model need to survive a failure that is not announced? Is it the fusion design,
   a teacher, or the training input?
P4 The study: one model, known components, frozen foundation backbone; vary training input and scheme only; three
   benchmarks; standard and public robustness protocols; two published fusion models re-trained the same way.
P5 Findings in order of the contributions (numbers from 9.2).
P6 Contributions list (9.3).

## 9.5 Evidence map (what each claim rests on, and what is still open)
| claim | measurement | status |
|---|---|---|
| fragility follows the training input | val EMM 48.42 -> 58.30 (two runs; eval configs differ, see discussion note 20261208-025027); depth removed -21.87 -> -6.29; RGB only 40.75 -> 62.70 | to be re-measured with one config |
| same in other architectures | DGFusion 31.53 -> 45.52, CAFuser -> 46.50 (test EMM; baselines trained at full severity, ISSUE-041) | measured; CAFuser reproduction EMM missing |
| removal alone vs removal + corruption | DRN-261207-02, three runs | trained 12-10, evaluation running |
| teacher / two-pass variants add nothing | DELIVER: EMA -0.08 / +0.20, input-matched -0.94 / -0.95, two-pass + frozen teacher -1.12 / -1.09, symmetric two-pass -0.98 (clean, 2 runs); MUSES, MCubeS EMA below or equal | measured |
| baseline accuracy | DELIVER test 58.86 (3 runs), MUSES test 80.20 (one run), MCubeS 57.92 (2 runs) | measured |
| public robustness protocol (DELIVER val) | single pass, benchmark kit | measured on levine for two runs, not yet read by this session; third run open |
| equal backbone size | DINOv3-B: MUSES 77.73 vs FuseAdapt 80.16, MCubeS 54.38 vs 57.62; DELIVER evaluated, value not yet read | reported as is |
| accuracy cost | DELIVER test +1.43, DELIVER val -1.03, MCubeS -1.43 (vs no corruption training) | measured |
