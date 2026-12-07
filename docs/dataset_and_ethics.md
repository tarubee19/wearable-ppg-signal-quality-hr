# Dataset and ethics

**Multi-site PPG** (Shao, Ye, Liu, Englhardt, Narayanswamy, Iyer, Xue; arXiv:2605.17859, 2026), hosted on Hugging Face `snowballlab/Multisite-PPG`.
- **Licence:** data **CC BY-NC 4.0** (attribution, non-commercial); dataset code GPL-3.0.
- **Not redistributed here:** this repository contains no raw or windowed signals. It holds only derived, aggregate results (per-participant metrics, summary statistics), which the licence permits with attribution for non-commercial research.
- **Participants:** 20 adults (P1–P20), recorded in the wild while wearing earring, ring, watch and necklace PPG with a Polar chest-ECG reference. Ethics approval and consent were handled by the dataset authors (see their paper).
- **Identifiers:** participant IDs (P1–P20) are the dataset's own pseudonyms, and no other identifiers are present.

| Device | Valid windows | Notes |
|---|---|---|
| Earring (primary) | 692,577 | 192 h; reference HR 83.1 ± 15.8 bpm (range 40–179) |
| Ring | 774,046 | exploratory site comparison |
| Watch | 904,541 | exploratory |
| Necklace | 904,550 | exploratory |

Further documentation of the windowed release (keys, sampling rates, caveats): [`dataset_inventory.md`](dataset_inventory.md) and [`data_dictionary.md`](data_dictionary.md). Section B of the inventory describes PulseDB, which belongs to the separate BP extension and is not used here.
