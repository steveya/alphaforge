# Bounded return panels for macro allocation

[ALP-56](https://linear.app/quant-macro/issue/ALP-56) supplies a small public view for dated return observations in support of [MAC-2](https://linear.app/quant-macro/issue/MAC-2). The source parser and licensed snapshot stay in macro-strategy. The return-panel module is additive and isolated from the concurrent v1.0 release work.

Validate availability, revisions, missing data and ambiguous keys with synthetic tests and the existing temporal/PIT regression suite. The source-specific reader owns the physical data boundary before rows reach this module.
