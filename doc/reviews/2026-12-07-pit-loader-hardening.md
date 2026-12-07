# PIT and loader hardening review

Three independent passes reviewed the integrated change from `f1173ce` to
`d53d704`. They covered raw provider/HTTP loaders, canonical adapters and PIT
storage, and First Rate artifacts, feature alignment, and trading calendars.

| Finding | Disposition and evidence |
| --- | --- |
| Latest-only providers could stamp a response before it arrived. A redirect could forward an authentication header. | Moved availability sampling after the response or archive read. Authentication headers are restricted to the original request. Offline BLS and HTTP regressions exercise both boundaries. |
| CFTC swaps accepted date labels as release instants. EIA accepted duplicate dates across pages. A first row of HTML header cells could be lost without an optional parser. | Use the Eastern date-availability policy, reject duplicate period identity, and recognize positional headers using the loader's column requirements. Added offline fixtures for each case. |
| DTCC could promote date labels or retrieval times to durable release timestamps. UTC midnight could also separate the acquired window from its cache key. | Require timestamp evidence for contributions to built-in canonical aggregates and share one window planning timestamp with cache lookup and writes. Tests cover an archive crossing midnight and missing or date-only evidence. |
| Namespace enforcement broke the existing positioning factory with injected CFTC and DTCC sources. | Reuse a private in-memory cache per unnamed instance. An explicit stable namespace enables durable reuse. Adapter tests check both isolation modes, and the downstream factory constructs all three adapters. |
| A legacy panel could discard release metadata under narrow projection, and a market template could select a future revision. | Keep declared release evidence through filtering and apply the cutoff before selecting the latest market row. Tests check mixed availability clocks and a legacy source with a later correction. |
| Derived invalidations could erase another producer's values. | Track the producer of previous output when generating invalidations. Tests cover observation paths, expression graphs, revision paths, and an intervening competing write. |
| Dataset alignment could collide across midnight labels and explicit closes, reject older target index names, or drop valid row support from zero-column inputs. | Keep explicit close rows on collisions, accept older two-level indexes, and align by row support. Tests cover feature, target, and composition entry points. |

Delta review also checked that subclasses inheriting the built-in DTCC fetch
retain the release-evidence guard and that nonempty feature frames without an
entity level fail explicitly. Both cases have focused regressions.

The release roadmap covers immutable cache acquisition clocks, atomic
publication of whole PIT runs, and pinned replay after same-release corrections
or fitted-state collisions. Daily timestamp grids interpret UTC midnight as a
session label. Use an explicit event grid for actual closes at that instant.
