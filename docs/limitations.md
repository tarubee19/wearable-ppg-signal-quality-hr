# Limitations

1. **Sample size:** 20 participants, so CIs are wide and modest effects are hard to pin down. The analysis has the power of 20 independent units, not of 692,577 windows.
2. **H2 seed dependence:** the 0.26 bpm fusion gain is the seed-0 result. The primary H2 comparison was fixed in a registry amendment made after the overall CNN ΔMAE had been seen and before the motion-stratified result (`docs/hypothesis_registry.md`, Amendments). With two further training seeds, the gains were 0.02 bpm (CI −0.04 to 0.09; 10/10 improved/worsened) and 0.25 bpm. The 3-seed mean is 0.18 bpm (CI 0.07–0.33; p = 0.001). Fusion helps on average, but by less than seed 0 alone suggests.
3. **H2 motion:** ACC helped in every motion tercile but not more at high motion. The ACC units are undocumented, so motion terciles are relative. Hand-crafted ACC features did **not** help the classical models on the earring (gradient boosting 2.92 → 3.11 bpm).
4. **H3 trade-off:** quality-aware rejection improves the windows that are reported at the cost of reporting 25 % fewer of them. The AURC advantage over random rejection did not reach significance. In exploratory analyses, harmonic SNR ranked best, but it was added post hoc and needs confirmation.
5. **H4 scope:** H4 compares two splits of one dataset and one model. It quantifies optimism for this setting; it is not a universal leakage estimate.
6. **Other sites:** they differ in hardware, contact pressure and wear time, so site differences cannot be attributed to anatomy.
7. **Reference timing:** the reference HR is an ECG-derived window median, and the dataset's phone-clock alignment is adequate for window-level HR but not for pulse-timing analyses.
8. **No BP:** the project estimates HR only. It provides no evidence about blood-pressure estimation.
