# ALP-45 HTTP acquisition clock review

Reviewed the HTTP receipt and publication boundary, the registry/API loaders,
and the document and mixed release-evidence loaders independently.

- The cache publishes the receipt and payload through one replacement. Tests
  cover an interrupted replacement, concurrent readback, corrupt and legacy
  entries, fresh and cached receipts, identical-byte refresh, and UTC rollover.
- Source clock coverage includes Ezoic at exact cutoffs, EIA pages with
  different clocks, overlapping MOF releases, and explicit release precedence
  in swaps, SPF, and DTCC. Raw DTCC retrieval fallback cannot satisfy canonical
  release evidence.
- Full regression testing caught a globally replaced `get_bytes` method that
  the new path bypassed. The repair keeps the bytes reader in control unless a
  receipt reader was explicitly supplied or both readers use the built-in
  behavior. The existing Eurex registry regression covers this route.
- Independent review reproduced wrong UTC dates from offset-aware custom
  receipts and uncovered a dropped receipt on a duck-typed client. The repair
  accepts a receipt-aware client, normalizes to UTC, and rejects a receipt
  clock without timezone evidence. Targeted tests cover the reviewed cases.
