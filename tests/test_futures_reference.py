import json
from datetime import date
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path

import pytest

from alphaforge.futures import (
    FirstRateFuturesAdapter,
    FirstRateFuturesConfig,
    FirstRateFuturesLoader,
    FuturesContractId,
    FuturesReference,
)

FIXTURE = Path(__file__).parent / "fixtures" / "futures_reference_pilot.json"
CUTOFF = "2026-02-05T15:00:00Z"


def _write(tmp_path, data):
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_pilot_contract_terms_and_first_rate_aliases():
    catalog = FuturesReference.read(
        FIXTURE, expected_sha256=sha256(FIXTURE.read_bytes()).hexdigest()
    )
    es = catalog.resolve_alias("first_rate_futures", "ES_M26", as_of=CUTOFF)
    assert es == catalog.get(FuturesContractId("CME", "ES", "2026-06"), as_of=CUTOFF)
    assert catalog.resolve_alias("paper_fixture", "ESM26", as_of=CUTOFF) == es
    assert es.tick_value == Decimal("12.50")
    assert es.settlement == "cash"
    assert es.first_notice_date is None
    assert es.last_trade_at.isoformat() == "2026-06-18T13:30:00+00:00"
    zn = catalog.resolve_alias("first_rate_futures", "ZN_H26", as_of=CUTOFF)
    assert zn.first_position_date == date(2026, 2, 26)
    assert zn.first_notice_date == date(2026, 2, 27)
    assert zn.first_delivery_date == date(2026, 3, 2)
    assert zn.settlement == "physical"
    assert zn.tick_value == Decimal("15.625")
    assert zn.parse_price("112-16+") == Decimal("112.515625")
    assert zn.parse_price("112-165") == zn.parse_price("112.515625")
    assert zn.parse_price("112-16") == Decimal("112.5")
    with localcontext() as context:
        context.prec = 2
        assert zn.tick_value == Decimal("15.625")
        assert zn.parse_price("112-16+") == Decimal("112.515625")
    cl = catalog.resolve_alias("first_rate_futures", "CL_J26", as_of=CUTOFF)
    assert cl.tick_value == Decimal("10")
    assert cl.parse_price("-37.63") == Decimal("-37.63")
    fesx = catalog.resolve_alias("first_rate_futures", "FESX_H26", as_of=CUTOFF)
    assert fesx.contract_id.venue == "EUREX"
    assert fesx.currency == "EUR" and fesx.tick_value == Decimal("10")


def test_exact_reference_alias_joins_existing_first_rate_catalog(tmp_path):
    path = tmp_path / "source"
    path.mkdir()
    (path / "ES_M26_5min.txt").write_text(
        "2026-02-04 09:30:00,6000,6001,5999,6000,10\n", encoding="ascii"
    )
    (path / "FESX_H26_5min.txt").write_text(
        "2026-02-04 09:30:00,5900,5901,5899,5900,10\n", encoding="ascii"
    )
    metadata = tmp_path / "venues.yaml"
    metadata.write_text(
        'defaults: {timezone: America/Chicago, session_open_local: "17:00", session_close_local: "16:00"}\n'
        "roots:\n  ES: {venue: CME}\n"
        '  FESX: {venue: EUREX, timezone: Europe/Berlin, session_open_local: "01:10", session_close_local: "22:00"}\n'
    )
    root = tmp_path / "artifacts"
    FirstRateFuturesLoader(
        FirstRateFuturesConfig(source_dir=path, artifact_root=root, metadata_path=metadata)
    ).ingest()
    entities = FirstRateFuturesAdapter(root).list_entities("futures.contract_5m_sparse")
    catalog = FuturesReference.read(FIXTURE)
    assert [
        catalog.resolve_alias("first_rate_futures", entity, as_of=CUTOFF).contract_id
        for entity in entities
    ] == [FuturesContractId("CME", "ES", "2026-06"), FuturesContractId("EUREX", "FESX", "2026-03")]


def test_holiday_and_open_intervals_are_distinct_from_missing_calendar_rows():
    catalog = FuturesReference.read(FIXTURE)
    day = date(2026, 4, 3)
    assert catalog.session("EUREX.FESX", day, as_of=CUTOFF).intervals == ()
    with pytest.raises(LookupError, match="session"):
        catalog.session("EUREX.FESX", date(2026, 4, 4), as_of=CUTOFF)
    day = date(2026, 3, 20)
    with pytest.raises(LookupError, match="session"):
        catalog.session("CME.ES", day, as_of=CUTOFF)
    session = catalog.session("CME.ES", day, as_of="2026-03-19T20:00:00Z")
    assert session.is_open_at("2026-03-19T22:00:00Z")
    assert session.is_open_at("2026-03-20T20:59:59Z")
    assert not session.is_open_at("2026-03-20T21:00:00Z")


def test_late_revisions_and_alias_replacements_respect_both_clocks(tmp_path):
    data = json.loads(FIXTURE.read_bytes())
    es = data["contracts"][0]
    data["contracts"].append(
        {
            **es,
            "available_at": "2026-02-06T12:00:00Z",
            "effective_from": "2026-02-09T00:00:00Z",
            "effective_until": "2026-03-01T00:00:00Z",
            "aliases": {"first_rate_futures": "ES_M26", "paper_fixture": "new"},
        }
    )
    catalog = FuturesReference.read(_write(tmp_path, data))
    earlier = catalog.resolve_alias("paper_fixture", "ESM26", as_of=CUTOFF)
    assert earlier == FuturesReference.read(FIXTURE).get(earlier.contract_id, as_of=CUTOFF)
    assert catalog.resolve_alias("paper_fixture", "ESM26", as_of="2026-02-08T12:00:00Z") == earlier
    assert catalog.resolve_alias("paper_fixture", "new", as_of="2026-02-09T00:00:00Z") != earlier
    with pytest.raises(LookupError, match="alias"):
        catalog.resolve_alias("paper_fixture", "ESM26", as_of="2026-02-09T00:00:00Z")
    with pytest.raises(LookupError, match="contract"):
        catalog.get(earlier.contract_id, as_of="2026-03-01T00:00:00Z")


def test_future_collision_cannot_rewrite_an_earlier_alias(tmp_path):
    data = json.loads(FIXTURE.read_bytes())
    data["contracts"][1]["aliases"]["paper_fixture"] = "ESM26"
    data["contracts"][1]["available_at"] = "2026-02-06T00:00:00Z"
    catalog = FuturesReference.read(_write(tmp_path, data))
    assert catalog.resolve_alias("paper_fixture", "ESM26", as_of=CUTOFF).contract_id.root == "ES"
    with pytest.raises(ValueError, match="Ambiguous"):
        catalog.resolve_alias("paper_fixture", "ESM26", as_of="2026-02-06T00:00:00Z")


def test_digest_naive_clocks_and_required_delivery_fields_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="SHA-256"):
        FuturesReference.read(FIXTURE, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="timezone"):
        FuturesReference.read(FIXTURE).session("CME.ES", date(2026, 3, 20), as_of="2026-03-20")
    data = json.loads(FIXTURE.read_bytes())
    data["contracts"][1]["first_delivery_date"] = None
    with pytest.raises(ValueError, match="first delivery"):
        FuturesReference.read(_write(tmp_path, data))


def test_session_revision_does_not_backfill_a_shortened_day(tmp_path):
    data = json.loads(FIXTURE.read_bytes())
    old = data["sessions"][1]
    later = {
        **old,
        "published_at": "2026-03-20T11:00:00-05:00",
        "available_at": "2026-03-20T11:02:00-05:00",
        "intervals": [["2026-03-19T17:00:00-05:00", "2026-03-20T12:00:00-05:00"]],
    }
    data["sessions"].append(later)
    catalog = FuturesReference.read(_write(tmp_path, data))
    day = date(2026, 3, 20)
    query = "2026-03-20T20:00:00Z"
    assert catalog.session("CME.ES", day, as_of="2026-03-20T16:01:00Z").is_open_at(query)
    amended = catalog.session("CME.ES", day, as_of="2026-03-20T16:02:00Z")
    assert not amended.is_open_at(query)
    assert amended.published_at.isoformat() == "2026-03-20T16:00:00+00:00"


@pytest.mark.parametrize(
    ("table", "changes", "error"),
    [
        ("contracts", {"effective_till": "2026-04-01"}, "Unknown.*effective_till"),
        ("contracts", {"published_at": "2026-03-01T00:00:00Z"}, "published_at"),
        ("contracts", {"last_trade_at": "2026-06-19T18:00:00Z"}, "expiry date"),
        ("contracts", {"exchange_timezone": "Not/A_Zone"}, "timezone"),
        ("contracts", {"tick_size": 0.25}, "exact decimal"),
        (
            "sessions",
            {"intervals": [["2026-04-04T08:00:00Z", "2026-04-04T10:00:00Z"]]},
            "session date",
        ),
    ],
)
def test_reject_malformed_normalized_reference(tmp_path, table, changes, error):
    data = json.loads(FIXTURE.read_bytes())
    data[table][0].update(changes)
    with pytest.raises(ValueError, match=error):
        FuturesReference.read(_write(tmp_path, data))
