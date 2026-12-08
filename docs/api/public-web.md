# Public Web API

`alphaforge.data.public_web` contains source loaders for public datasets that do
not justify a dedicated adapter package but still need stable schemas,
deterministic normalization, and point-in-time-safe `asof_utc` handling.

Latest-only exports without release evidence use the original successful
response time as a conservative availability bound. Cache hits keep that
timestamp. A historical `Query.asof` before it excludes those rows. The
source's observation dates still apply to `start` and `end`. An injected
HTTP client can supply the payload and a timezone-aware retrieval time through
`get_response(...)`. Clients that supply only bytes fall back to the loader's
time after the read.

These public-web loaders are part of the legacy/raw-loader `DataSource`
surface. They remain supported because the public-web pack has not been fully
adapterized, but they are not the canonical general loading contract for new
code outside this loader family.

## Public entry points

- `alphaforge.data.public_web.default_public_web_sources()` builds the default
  raw-loader registry used by compatibility-oriented `DataContext` bootstrap
  code.
- `alphaforge.data.public_web` re-exports the concrete public loader classes.
- `alphaforge.default_public_web_sources()` mirrors the same registry at the
  package root for convenience.

## Default source catalog

### Registry-backed APIs

| Source name | Class | Table(s) |
| --- | --- | --- |
| `bcb_sgs` | `BCBSGSDataSource` | `bcb_sgs_series` |
| `bea` | `BEADataSource` | `bea_series` |
| `bls` | `BLSDataSource` | `bls_series` |
| `destatis_genesis` | `DestatisGenesisDataSource` | `destatis_series` |
| `ecb_sdmx` | `ECBSDMXDataSource` | `ecb_sdmx_series` |
| `eia` | `EIADataSource` | `eia_series` |
| `eurostat` | `EurostatDataSource` | `eurostat_series` |
| `ibge_sidra` | `IBGESidraDataSource` | `ibge_sidra_series` |

BEA's headline and core monthly PCE prices use
`BEA:NIPA:T20804:L1:M:PCEPI` and `BEA:NIPA:T20804:L6:M:COREPCE`. The older
L2/L3 repository keys remain aliases for the corrected series. The EIA
gasoline entry selects the national weekly regular series, and SIDRA's IPCA
rate and index entries select their separate source variables.

For current 2025-base HICP, request `ECB:HICP:EA:CP00:I25`,
`EUROSTAT:HICP:EA:TOTAL:I25`, or `EUROSTAT:HICP:DE:TOTAL:I25`. The earlier
2015-base entity IDs continue to select the archived dataflows.
[ECB HICP](https://data.ecb.europa.eu/data/datasets/HICP/data-information) · [Eurostat HICP](https://ec.europa.eu/eurostat/databrowser/product/view/prc_hicp_minr)

The default GENESIS entries use authenticated POST requests for the monthly
CPI and HICP exports. Configure `DESTATIS_GENESIS_KEY` or
`DESTATIS_GENESIS_USER` and `DESTATIS_GENESIS_PASS`.
[GENESIS API examples](https://genesis.destatis.de/datenbank/online/docs/20250505_python_post_logincheck_tablefile_cubefile.pdf)

### Tabular and document loaders

| Source name | Class | Table(s) |
| --- | --- | --- |
| `cme_productslate` | `CMEProductSlateSource` | `cme.productslate.reference` |
| `ec_weekly_oil_bulletin` | `ECWeeklyOilBulletinDataSource` | `ec_oil_bulletin_weekly` |
| `eurex_refdata_contracts` | `EurexRefdataContractsSource` | `eurex.refdata.contracts` |
| `eurex_stats_daily` | `EurexStatsDailySource` | `eurex.stats.daily` |
| `ezoic_adrevenue_daily` | `EzoicAdRevenueDailySource` | `ezoic.adrevenue.daily` |
| `frb_term_structure` | `FRBTermStructureBenchmarkSource` | `frb.term_structure` |
| `lch_cdsclear_daily` | `LCHCDSClearDailySource` | `lch.cdsclear.daily` |

The Eurex contract reference loader requires a normalized JSON export. Set
`EUREX_REFDATA_API_URL` for the default registry or pass `api_url` to the
constructor. The export can contain a top-level array or a `data` array of
contract records. Each record needs a nonempty `symbol` or `contract_symbol`.
The schema remains discoverable without a configured export, and fetch raises
`UnsupportedOperationError` in that case. The native GraphQL API represents
contracts at a finer grain than this loader's symbol and expiry-month identity.
[Eurex Reference Data API](https://www.eurex.com/ex-en/data/free-reference-data-api) · [Eurex contract identification](https://www.eurex.com/ex-en/support/initiatives/project-readiness/Next-Generation-ETD-Contracts-2573568)

### Archive and batch loaders

| Source name | Class | Table(s) |
| --- | --- | --- |
| `b3_historical_quotes` | `B3HistoricalQuotesDataSource` | `b3_equity_quotes_daily` |
| `cftc_cot` | `CFTCCoTSource` | `cftc.cot.tff` |
| `cftc_cot_disagg` | `CFTCDisaggregatedCoTSource` | `cftc.cot.disagg` |
| `cftc_swaps_weekly` | `CFTCWeeklySwapsSource` | `cftc.swaps.weekly` |

Archive-backed CFTC loaders now raise an explicit failure when a requested
archive cannot be downloaded or parsed, rather than silently skipping the bad
year and returning partial history.

For the raw public-web CoT loaders, entity filtering uses the raw loader
`entity_id` contract, not adapter `series_key` values. The disaggregated
commodity loader `cftc.cot.disagg` uses entity ids of the form
`futures.{contract_code}.{trader_category}.cftc` and exposes metric columns
such as `long_positions`, `short_positions`, `spread_positions`,
`open_interest`, `change_long`, and `change_short`.
Soybeans, soybean oil, and soybean meal retain separate contract codes:
`soybeans`, `soybean_oil`, and `soybean_meal`.

CoT query bounds apply to publication dates, calculated using the existing
report-date-plus-three-business-days rule. Archive selection includes the
preceding report year when that lag crosses January 1, and the returned rows
are still filtered to the requested publication dates. This rule models the
traditional release schedule. Actual early, delayed, and semiweekly releases
can differ. [CFTC semiweekly schedule announcement](https://www.cftc.gov/PressRoom/PressReleases/9316-26)

Weekly swaps archive discovery includes every year between supplied query
bounds. A missing start or end leaves that side open. Links without a year
remain eligible for download, with their rows filtered by the query dates.
Discovery treats years in export filenames as observation years. Use `file_urls`
for publication-dated files that may contain prior-year observations.
The loader accepts flattened CSV and workbook exports, including supported ZIP
members, through `file_urls` or an index containing export links. The official
report-page archive uses tables with different breakdowns, so an archive with
no supported exports raises an error. `week_ending` labels the observation
period. Availability uses a supplied release timestamp, the end of the named
release day in Eastern time, or the loader's retrieval time.
[CFTC archive](https://www.cftc.gov/MarketReports/SwapsReports/Archive/index.htm) · [CFTC release schedule](https://www.cftc.gov/MarketReports/SwapsReports/ReleaseSchedule/index.htm)

### Outliers and provider-specific loaders

| Source name | Class | Table(s) |
| --- | --- | --- |
| `anp_fuel_prices` | `ANPFuelPricesDataSource` | `anp_fuel_prices_weekly` |
| `dtcc_ppd` | `DTCCPPDSource` | `dtcc.ppd.events`, `dtcc.ppd.daily` |
| `mof_jgb_yields` | `MOFJGBYieldCurveSource` | `mof.jgb.yields` |
| `philadelphia_spf` | `PhiladelphiaSPFMeanLevelSource` | `philadelphia.spf.mean_level` |

B3 monetary volume is decoded with the exchange's two implied decimal places
in the original quote units. [B3 COTAHIST layout](https://www.b3.com.br/data/files/33/67/B9/50/D84057102C784E47AC094EA8/SeriesHistoricas_Layout.pdf#page=5)

`DTCCPPDSource` remains the low-level raw-loader surface for DTCC. Canonical
adapter-backed access for the first DTCC families now lives in
`alphaforge.data.sources.dtcc` through `DTCCFXAdapter` (`dtcc.fx`) and
`DTCCIRSAdapter` (`dtcc.irs`).

DTCC combines event reporting times with available file publication times.
When an identified event appears in multiple files, its availability is the
earliest supported copy. Daily results aggregate reports visible by the cutoff
and cover the files listed by the provider.

## Shared helper layers

These helpers reduce boilerplate inside `alphaforge.data.public_web`, but they
are still internal implementation utilities rather than a broad compatibility
promise for third-party extensions.

| Helper module | Purpose |
| --- | --- |
| `base.py` | shared HTTP client setup, empty-frame construction, and finalization |
| `finalize.py` | schema-aware projection, sorting, entity/date filtering, and `asof_utc` handling |
| `schema_helpers.py` | concise `TableSchema` builders for daily panels, single-value series, and event tables |
| `registry_api.py` | shallow base for registry-driven entity loaders |
| `tabular.py` | helpers for HTML/XLSX/CSV document parsing and column resolution |
| `archive.py` | helpers for archive discovery, deterministic fetch planning, yearly archive planning, and ZIP member reads |

## Authoring guidance

For new loaders or refactors, use the contributor workflow in the
[public-web source authoring guide](../guides/public-web-source-authoring.md).
That guide covers helper-family selection, registry and export wiring,
defensive parsing, and the required test and doc updates.
