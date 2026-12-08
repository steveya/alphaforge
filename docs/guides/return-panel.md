# Bounded return panels

Use `alphaforge.time.return_panel.ReturnPanel.from_records` for versioned decimal returns. Each row has an observation, series ID, availability timestamp, and return. A source-specific reader supplies the immutable snapshot identifier and chooses observed availability or an explicit research convention. Date-only inputs are interpreted in UTC.

Call `as_of(cutoff)` to select the latest available vintage per observation and series. A reported missing return remains missing, including when a later revision reports a value. To keep future returns outside a development process, bound the source read itself before constructing the panel.
