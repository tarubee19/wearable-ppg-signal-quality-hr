# Research overview

**Question.** How can heart-rate estimates from wearable earlobe PPG be made *reliable* — and how do we measure that honestly?

**Four pre-registered hypotheses** (2026-12-04, before any model was run on real data; [`hypothesis_registry.md`](hypothesis_registry.md)):
1. **H1:** signal quality predicts estimation error.
2. **H2:** accelerometer fusion improves HR, especially under motion.
3. **H3:** quality-aware rejection lowers the error of the estimates that are reported.
4. **H4:** participant-independent evaluation is more demanding than random-window evaluation.

**Main findings:**
- **H1:** a label-free composite SQI ranks window reliability in every participant.
- **H3:** gating on that SQI cuts retained-window error by 19–21 % while keeping 75 % of windows.
- **H2:** multimodal PPG + ACC fusion lowers person-level error for 19 of 20 people.
- **H4:** testing on people the model has never seen raises the error from 1.94 to 3.03 bpm. Two ways to express the same gap: random-window evaluation *understated* the unseen-person error by 36 % ((3.03 − 1.94) / 3.03), while the unseen-person error is 57 % *higher* than the random-window error ((3.03 − 1.94) / 1.94). The first is the headline figure used elsewhere in this repository.

**Scope.** Heart rate only, from the Multi-site PPG earring (20 participants). No blood-pressure estimation is performed or claimed.

**Relation to earlobe-cuff BP research.** The transferable methods are earlobe/optical signal processing, quality assessment under motion, sensor fusion, abstention, and participant-disjoint validation. Nothing here estimates BP.
