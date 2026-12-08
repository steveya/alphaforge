# Bounded return panels

Use `alphaforge.time.return_panel.ReturnPanel.from_records` for versioned decimal returns. Each row has an observation, series ID, availability timestamp, and return. The observation, series and availability together form a unique key. A source-specific reader supplies the immutable snapshot identifier and chooses observed availability or an explicit research convention. Use explicit dates or timestamps. Date-only inputs are interpreted in UTC.

Call `as_of(cutoff)` to select the latest vintage available at the cutoff for each observation and series. A reported missing return stays missing in that vintage. The caller sets any staleness limit and bounds the physical read at the source, for example by opening an immutable snapshot with a verified end month.

See [PIT availability and version identity](pit-version-identity.md) for
the relationship between source snapshot IDs and store version pins.
