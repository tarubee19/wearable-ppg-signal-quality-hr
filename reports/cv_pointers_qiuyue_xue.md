# CV pointers — tailored to Prof. Qiuyue (Shirley) Xue, Purdue EURO SURF 2027 (LPII: Continuous BP Monitoring with a Wearable Earlobe Cuff)

All numbers are verified against `results/source/hypothesis_tests.json`. This project estimates **heart rate** from earring PPG. It does not estimate blood pressure.

## 1. Three strong CV bullets

**Reliability-Aware Heart-Rate Estimation from Wearable Earlobe PPG** | Python, PyTorch, scikit-learn | github.com/tarubee19/wearable-ppg-signal-quality-hr
- Built a reliability-aware earlobe-PPG heart-rate pipeline on 692,577 windows from 20 participants. A label-free signal-quality index predicted estimation error in all 20 participants (ρ = −0.26, 95 % CI −0.30 to −0.22).
- Improved the accuracy of reported estimates by 19–21 % through quality-aware rejection at 75 % coverage, for example 2.37 → 1.92 bpm for a PPG + accelerometer CNN, using thresholds learned only on validation participants. PPG + accelerometer fusion cut person-level error from 2.63 to 2.37 bpm, with 19/20 participants improved.
- Designed pre-registered, participant-independent evaluation with bootstrap CIs and Holm-corrected tests. Showed that a random-window split understates error by 36 % (1.94 vs 3.03 bpm).

## 2. Two-line project description

Pre-registered study of reliability-aware heart-rate estimation from a PPG earring (Multi-site PPG; 20 participants, 692k windows): signal-quality indices, PPG–accelerometer CNN fusion, quality-aware abstention, and participant-independent validation.
Signal quality predicted error in 20/20 participants, quality gating cut reported-estimate error by about 20 % at 75 % coverage, and honest evaluation revealed a 36 % error understatement in random-window testing.

## 3. Version emphasising signal processing and physiological sensing

- Processed earring PPG and 3-axis accelerometer data (100 Hz) against an ECG reference. The pipeline used band-pass filtering, FFT and peak-based HR, and five label-free signal-quality indices (SNR, harmonic SNR, spectral concentration, template correlation, IBI plausibility).
- Showed that a composite SQI ranks heart-rate error in every participant: windows in the lowest-quality tercile had 1.78 bpm higher error. Used the SQI to withhold unreliable estimates, so that the fused CNN reached 1.92 bpm on reported windows.

## 4. Version emphasising ML and rigorous subject-independent validation

- Trained 1-D CNN and two-branch PPG + accelerometer CNNs under participant-disjoint 5-fold cross-validation with validation-only threshold selection, and checked robustness over 3 training seeds. The fusion model reduced person-level error by 0.26 bpm, with 19/20 participants improved (Holm p = 1.9 × 10⁻⁴); the 3-seed mean was 0.18 bpm (CI 0.07–0.33).
- Quantified evaluation leakage: the same model scored 1.94 bpm under a random-window split but 3.03 bpm on unseen people, 19/20 participants worse, a 36 % understatement. Pre-registered all hypotheses and logged every amendment before seeing the corresponding results.

## 5. Version emphasising research fit with wearable earlobe-cuff BP monitoring

- Developed reliability-aware analysis of **earlobe** PPG on an earring device dataset co-authored by Prof. Xue's group. The work covered quality assessment under real-world motion, multimodal sensor fusion and abstention on unreliable windows, with participant-independent validation.
- These are methods directly transferable to PPG-based BP research such as an earlobe cuff: trusting a physiological estimate only when signal quality supports it, and validating on people the model has never seen. The study itself estimates heart rate, not BP.

## 6. Relevance to Prof. Xue's lab (short paragraph)

Prof. Xue's earlobe-cuff project depends on extracting reliable information from earlobe PPG under real conditions, and on evaluating that information honestly. In this study I worked with earlobe PPG from an earring device (Multi-site PPG, co-authored by her group) and showed three things for heart rate:
1. Label-free signal quality predicts when an estimate is wrong.
2. Withholding low-quality windows improves the accuracy of what is reported, at a measurable coverage cost.
3. Participant-independent evaluation is essential, because random-window evaluation understated error by 36 %.

These are skills I would bring to the cuff's signal-processing and ML pipeline: quality gating, sensor fusion and leakage-free validation. I make no claim that this work estimates BP or validates the cuff.

## 7. Interview explanation of H1–H4 (≈ 60 seconds)

"I asked how to make wearable PPG heart-rate estimates trustworthy, using a PPG earring dataset with 20 people and ECG ground truth. I pre-registered four hypotheses.

- **H1:** a label-free signal-quality score should predict error. It did, in all 20 people, with a correlation of about −0.26.
- **H3:** if quality predicts error, you can refuse to report bad windows. Keeping the best 75 % of windows, with thresholds chosen only on validation people, cut error from 2.37 to 1.92 bpm for my best model, while random rejection changed nothing.
- **H2:** adding the accelerometer to a CNN lowered person-level error from 2.63 to 2.37 bpm for 19 of 20 people. The gain wasn't specifically larger during motion, and it varied across training seeds, so I report the three-seed mean of 0.18 bpm.
- **H4:** I tested how much evaluation design matters. The same model looked 36 % better under a random window split than on unseen people.

So the output of a wearable should be an estimate plus a reason to trust it, validated on new users."

## 8. Why H4 matters (truthful explanation)

Consecutive 8-s windows overlap by 7 s and come from the same person's physiology, skin and device fit. In a random split, the model is tested on near-copies of windows it trained on, so it is rewarded for memorising individuals. Participant-disjoint evaluation asks the question that matters for a product or a clinical study: how well does it work for someone new?

In this dataset the difference was 1.94 vs 3.03 bpm, and it was concentrated in a few participants whose signals were unlike anyone else's (one went from 1.8 to 7.1 bpm). This is a measured gap for one model and one dataset, not a universal constant. It is a strong reason to report participant-level, unseen-person results in any wearable study, including earlobe BP work.
