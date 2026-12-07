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
- **H4:** testing on people the model has never seen raises the error estimate by 57 % relative to a random-window split, which hides that gap.

**Scope.** Heart rate only, from the Multi-site PPG earring (20 participants). The original project codebase also contained a separate exploratory blood-pressure extension on PulseDB (registry items H5/H6). That extension is **not part of this repository** and none of its results are reported here.

**Relation to earlobe-cuff BP research.** The transferable methods are earlobe/optical signal processing, quality assessment under motion, sensor fusion, abstention, and participant-disjoint validation. Nothing here estimates BP.
