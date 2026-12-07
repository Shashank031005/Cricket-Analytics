# Decisions and rationale

- D1: ODI World Cup CSV (241 matches) is the main source; the 265 JSON files were not integrated (audit/validation only).
- D2: Original midsem material was not available. The midsem topic is reconstructed inside the Chase Success module from the 2023 ODI World Cup rows of the new CSV. Replace when the original files arrive.
- D3: Raw files untouched. ODI World Cup matches are tagged inside the ODI file (202 of 241 found; the rest are 2023 matches after the ODI file ends) and T20 World Cup matches inside the T20I file (221 of 334; the T20I file ends 2023-08-22). Cross-format comparisons use `*_excl_wc` variants.
- D4: Only validated venue attributes are exposed (placeholder coordinates withheld).
- Women's rows: removed as derived men-only copies (IPL league, T20 WC competition) and by name-based detection for the ODI file.
- Chronological, match-grouped splits are used for every supervised task.
- Over-end snapshots are the unit for chase model training; delivery-level states are used for statistics and similarity.
