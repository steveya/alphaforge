"""Point-in-time reference data for listed futures contracts and sessions."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, localcontext
from hashlib import sha256
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_MONTH = re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])")
_TIMESTAMP = re.compile(
    r"([0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2})"
    r"(?:\.([0-9]{1,6}))?(Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)
_TREASURY_PRICE = re.compile(r"(-?)([0-9]+)[-']([0-9]{2})([+50])?")
_DELIVERY_FIELDS = ("first_position_date", "first_notice_date", "first_delivery_date")
_COMMON_FIELDS = {"available_at", "source", "calendar", "exchange_timezone"}
_SPEC_FIELDS = (
    _COMMON_FIELDS
    | set(_DELIVERY_FIELDS)
    | {
        "venue",
        "root",
        "delivery_month",
        "effective_from",
        "aliases",
        "currency",
        "quote_unit",
        "price_format",
        "multiplier",
        "tick_size",
        "last_trade_at",
        "expiry_date",
        "settlement",
    }
)
_SESSION_FIELDS = _COMMON_FIELDS | {"session_date", "intervals"}


def _label(value: object, field: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field} requires a nonempty string with no surrounding whitespace")
    return value


def _utc(value: object, field: str) -> datetime:
    if isinstance(value, str):
        match = _TIMESTAMP.fullmatch(value)
        if match is None:
            raise ValueError(
                f"{field} requires an ISO timestamp with timezone and microsecond precision or coarser"
            )
        wall, fraction, offset = match.groups()
        if offset == "-00:00":
            raise ValueError(f"{field} requires a known UTC offset")
        seconds = f".{fraction.ljust(6, '0')}" if fraction else ""
        value = datetime.fromisoformat(f"{wall}{seconds}{'+00:00' if offset == 'Z' else offset}")
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError(f"{field} requires an explicit timezone offset")
    if getattr(value, "nanosecond", 0):
        raise ValueError(f"{field} does not support sub-microsecond precision")
    return value.astimezone(timezone.utc)


def _date(value: object, field: str) -> date:
    text = _label(value, field)
    parsed = date.fromisoformat(text)
    if parsed.isoformat() != text:
        raise ValueError(f"{field} requires an ISO calendar date")
    return parsed


def _decimal(value: object, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, str, int)):
        raise ValueError(f"{field} requires an exact decimal string or integer")
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{field} requires a valid decimal") from exc
    if not parsed.is_finite():
        raise ValueError(f"{field} requires a finite decimal")
    return parsed


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Futures reference JSON must use unique keys within each object")
    return result


def _records(value: object, table: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{table} requires an array of objects")
    return value


def _check_fields(row: dict[str, Any], required: set[str], *optional: str) -> None:
    if missing := required - row.keys():
        raise ValueError(f"Missing required futures reference fields: {sorted(missing)}")
    if unknown := row.keys() - required - set(optional):
        raise ValueError(f"Unknown futures reference fields: {sorted(unknown)}")


def _optional_utc(row: dict[str, Any], field: str) -> datetime | None:
    value = row.get(field)
    return _utc(value, field) if value is not None else None


def _provenance_clocks(row: dict[str, Any]) -> tuple[datetime | None, datetime]:
    published = _optional_utc(row, "published_at")
    available = _utc(row["available_at"], "available_at")
    if published is not None and published > available:
        raise ValueError("published_at must be at or before available_at")
    return published, available


def _exchange_zone(row: dict[str, Any]) -> ZoneInfo:
    label = _label(row["exchange_timezone"], "exchange_timezone")
    try:
        return ZoneInfo(label)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown exchange timezone: {label}") from exc


@dataclass(frozen=True, order=True)
class FuturesContractId:
    """Venue, venue root and four-digit-year delivery month for a listed expiry."""

    venue: str
    root: str
    delivery_month: str

    def __post_init__(self) -> None:
        _label(self.venue, "venue")
        _label(self.root, "root")
        if not isinstance(self.delivery_month, str) or not _MONTH.fullmatch(self.delivery_month):
            raise ValueError("delivery_month must use YYYY-MM")
        _date(f"{self.delivery_month}-01", "delivery_month")


@dataclass(frozen=True)
class FuturesContractSpec:
    """One dated version of exchange terms. Delivery events are exchange-local dates."""

    contract_id: FuturesContractId
    effective_from: datetime
    effective_until: datetime | None
    published_at: datetime | None
    available_at: datetime
    source: str
    aliases: Mapping[str, str]
    calendar: str
    exchange_timezone: str
    currency: str
    quote_unit: str
    price_format: Literal["decimal", "treasury_32nds"]
    multiplier: Decimal
    tick_size: Decimal
    last_trade_at: datetime
    expiry_date: date
    settlement: Literal["cash", "physical"]
    first_position_date: date | None
    first_notice_date: date | None
    first_delivery_date: date | None

    @property
    def tick_value(self) -> Decimal:
        """Cash value of one minimum price change per contract, in currency."""
        with localcontext() as context:
            context.prec = len(self.tick_size.as_tuple().digits) + len(
                self.multiplier.as_tuple().digits
            )
            return self.tick_size * self.multiplier

    def parse_price(self, value: str | Decimal | int) -> Decimal:
        """Normalize an exact decimal price or a supported Treasury 32nds quote."""
        if self.price_format == "treasury_32nds" and isinstance(value, str):
            if match := _TREASURY_PRICE.fullmatch(value):
                sign, whole, fraction, half = match.groups()
                numerator = int(fraction)
                if numerator >= 32:
                    raise ValueError("Treasury price has an invalid 32nds component")
                with localcontext() as context:
                    context.prec = len(whole) + 8
                    price = Decimal(whole) + Decimal(2 * numerator + (half in ("+", "5"))) / 64
                    return -price if sign else price
        return _decimal(value, "price")

    def to_record(self) -> dict[str, Any]:
        """Return a JSON-ready normalized row with exact decimal strings."""
        row = asdict(replace(self, aliases=dict(self.aliases)))
        identity = row.pop("contract_id")
        return {
            **identity,
            **{
                key: value.isoformat()
                if isinstance(value, date)
                else str(value)
                if isinstance(value, Decimal)
                else value
                for key, value in row.items()
            },
        }


def _contract(row: dict[str, Any]) -> FuturesContractSpec:
    _check_fields(row, _SPEC_FIELDS, "published_at", "effective_until")
    contract_id = FuturesContractId(*(row[key] for key in ("venue", "root", "delivery_month")))
    start = _utc(row["effective_from"], "effective_from")
    end = _optional_utc(row, "effective_until")
    published, available = _provenance_clocks(row)
    if end is not None and end <= start:
        raise ValueError("Contract effective_until must be after effective_from")
    raw_aliases = row["aliases"]
    if not isinstance(raw_aliases, dict) or not raw_aliases:
        raise ValueError("Contract aliases require a nonempty mapping from namespace to symbol")
    aliases = {
        _label(namespace, "alias namespace"): _label(symbol, "alias symbol")
        for namespace, symbol in raw_aliases.items()
    }
    currency = _label(row["currency"], "currency")
    if not re.fullmatch(r"[A-Z]{3}", currency):
        raise ValueError("currency must use a three-letter uppercase code")
    price_format = row["price_format"]
    if price_format not in ("decimal", "treasury_32nds"):
        raise ValueError("Unsupported contract price_format")
    multiplier = _decimal(row["multiplier"], "multiplier")
    tick_size = _decimal(row["tick_size"], "tick_size")
    if min(multiplier, tick_size) <= 0:
        raise ValueError("Contract multiplier and tick size must be positive")
    settlement = row["settlement"]
    if settlement not in ("cash", "physical"):
        raise ValueError("Contract settlement must be cash or physical")
    position, notice, delivery = (
        _date(row[key], key) if row[key] is not None else None for key in _DELIVERY_FIELDS
    )
    deadlines = [day for day in (position, notice, delivery) if day is not None]
    if settlement == "physical" and delivery is None:
        raise ValueError("Physical settlement requires a first delivery date")
    if settlement == "cash" and deadlines:
        raise ValueError("Cash-settled contracts must have null delivery dates")
    if deadlines != sorted(deadlines):
        raise ValueError("Contract position, notice and delivery dates must be chronological")
    zone = _exchange_zone(row)
    last_trade = _utc(row["last_trade_at"], "last_trade_at")
    expiry_date = _date(row["expiry_date"], "expiry_date")
    if last_trade.astimezone(zone).date() > expiry_date:
        raise ValueError("Last-trade date must be on or before the exchange-local expiry date")
    return FuturesContractSpec(
        contract_id=contract_id,
        effective_from=start,
        effective_until=end,
        published_at=published,
        available_at=available,
        source=_label(row["source"], "source"),
        aliases=MappingProxyType(aliases),
        calendar=_label(row["calendar"], "calendar"),
        exchange_timezone=zone.key,
        currency=currency,
        quote_unit=_label(row["quote_unit"], "quote_unit"),
        price_format=price_format,
        multiplier=multiplier,
        tick_size=tick_size,
        last_trade_at=last_trade,
        expiry_date=expiry_date,
        settlement=settlement,
        first_position_date=position,
        first_notice_date=notice,
        first_delivery_date=delivery,
    )


@dataclass(frozen=True)
class FuturesSession:
    """A known venue/product session. Empty intervals denote a declared closure."""

    calendar: str
    session_date: date
    exchange_timezone: str
    published_at: datetime | None
    available_at: datetime
    source: str
    intervals: tuple[tuple[datetime, datetime], ...]

    def is_open_at(self, instant: str | datetime) -> bool:
        """Check the time against this snapshot's half-open trading intervals."""
        utc = _utc(instant, "instant")
        return any(start <= utc < end for start, end in self.intervals)

    def to_record(self) -> dict[str, Any]:
        """Return a JSON-ready normalized row with intervals in UTC."""
        return {
            "calendar": self.calendar,
            "session_date": self.session_date.isoformat(),
            "exchange_timezone": self.exchange_timezone,
            "published_at": self.published_at.isoformat() if self.published_at else None,
            "available_at": self.available_at.isoformat(),
            "source": self.source,
            "intervals": [[start.isoformat(), end.isoformat()] for start, end in self.intervals],
        }


def _session(row: dict[str, Any]) -> FuturesSession:
    _check_fields(row, _SESSION_FIELDS, "published_at")
    raw = row["intervals"]
    if not isinstance(raw, list) or any(not isinstance(x, list) or len(x) != 2 for x in raw):
        raise ValueError("Session intervals require an array of [open, close] pairs")
    intervals = tuple(
        (_utc(start, "session open"), _utc(end, "session close")) for start, end in raw
    )
    if any(start >= end for start, end in intervals) or any(
        first[1] > second[0] for first, second in zip(intervals, intervals[1:])
    ):
        raise ValueError("Session intervals must be ordered and nonoverlapping")
    zone = _exchange_zone(row)
    day = _date(row["session_date"], "session_date")
    if intervals:
        first_day = intervals[0][0].astimezone(zone).date()
        last_day = (intervals[-1][1] - timedelta(microseconds=1)).astimezone(zone).date()
        if last_day != day or (day - first_day).days not in (0, 1):
            raise ValueError(
                "Intervals must span only the exchange-local session date and preceding day"
            )
    published, available = _provenance_clocks(row)
    return FuturesSession(
        calendar=_label(row["calendar"], "calendar"),
        session_date=day,
        exchange_timezone=zone.key,
        published_at=published,
        available_at=available,
        source=_label(row["source"], "source"),
        intervals=intervals,
    )


@dataclass(frozen=True)
class FuturesReference:
    """Read a frozen normalized reference export without changing the FirstRate store."""

    sha256: str
    _contracts: Mapping[FuturesContractId, tuple[FuturesContractSpec, ...]]
    _aliases: Mapping[tuple[str, str], frozenset[FuturesContractId]]
    _sessions: Mapping[tuple[str, date], tuple[FuturesSession, ...]]

    @classmethod
    def read(cls, path: Path, *, expected_sha256: str | None = None) -> FuturesReference:
        """Load and optionally verify the SHA-256 of the same bytes used for parsing."""
        content = path.read_bytes()
        digest = sha256(content).hexdigest()
        if expected_sha256 is not None and expected_sha256 != digest:
            raise ValueError("Futures reference SHA-256 does not match the expected digest")
        payload = json.loads(content, object_pairs_hook=_unique_object)
        if (
            not isinstance(payload, dict)
            or type(payload.get("schema_version")) is not int
            or payload["schema_version"] != 1
        ):
            raise ValueError("Unsupported futures reference schema version")
        if set(payload) != {"schema_version", "contracts", "sessions"}:
            raise ValueError("Futures reference requires contracts and sessions")
        contracts: dict[FuturesContractId, list[FuturesContractSpec]] = defaultdict(list)
        aliases: dict[tuple[str, str], set[FuturesContractId]] = defaultdict(set)
        sessions: dict[tuple[str, date], list[FuturesSession]] = defaultdict(list)
        seen_contracts: set[tuple[FuturesContractId, datetime, datetime]] = set()
        seen_sessions: set[tuple[str, date, datetime]] = set()
        for row in _records(payload["contracts"], "contracts"):
            spec = _contract(row)
            contract_key = (spec.contract_id, spec.effective_from, spec.available_at)
            if contract_key in seen_contracts:
                raise ValueError(
                    "Duplicate contract version for the same effective and availability clocks"
                )
            seen_contracts.add(contract_key)
            contracts[spec.contract_id].append(spec)
            for alias in spec.aliases.items():
                aliases[alias].add(spec.contract_id)
        for row in _records(payload["sessions"], "sessions"):
            session = _session(row)
            session_key = (session.calendar, session.session_date, session.available_at)
            if session_key in seen_sessions:
                raise ValueError("Duplicate session version for the same availability clock")
            seen_sessions.add(session_key)
            sessions[(session.calendar, session.session_date)].append(session)
        zones: dict[str, str] = {}
        records: Iterator[FuturesContractSpec | FuturesSession] = chain(
            chain.from_iterable(contracts.values()), chain.from_iterable(sessions.values())
        )
        for record in records:
            if (
                zones.setdefault(record.calendar, record.exchange_timezone)
                != record.exchange_timezone
            ):
                raise ValueError(f"Conflicting exchange timezones for calendar {record.calendar}")
        return cls(
            digest,
            MappingProxyType({key: tuple(rows) for key, rows in contracts.items()}),
            MappingProxyType({key: frozenset(ids) for key, ids in aliases.items()}),
            MappingProxyType({key: tuple(rows) for key, rows in sessions.items()}),
        )

    def _known_contract(
        self, contract_id: FuturesContractId, cutoff: datetime
    ) -> FuturesContractSpec | None:
        visible = (
            row
            for row in self._contracts.get(contract_id, ())
            if row.available_at <= cutoff and row.effective_from <= cutoff
        )
        latest = max(visible, key=lambda row: (row.effective_from, row.available_at), default=None)
        if (
            latest is not None
            and latest.effective_until is not None
            and cutoff >= latest.effective_until
        ):
            return None
        return latest

    def get(self, contract_id: FuturesContractId, *, as_of: str | datetime) -> FuturesContractSpec:
        """Resolve exchange terms effective and known by the specified instant."""
        cutoff = _utc(as_of, "as_of")
        spec = self._known_contract(contract_id, cutoff)
        if spec is None:
            raise LookupError(f"No known contract specification for {contract_id} at {cutoff}")
        return spec

    def contract_valid_until(
        self, contract_id: FuturesContractId, *, as_of: str | datetime
    ) -> datetime | None:
        """Return the earliest known end of the current terms, exclusive."""
        cutoff = _utc(as_of, "as_of")
        spec = self.get(contract_id, as_of=cutoff)
        end_dates = [
            row.effective_from
            for row in self._contracts.get(contract_id, ())
            if row.available_at <= cutoff < row.effective_from
        ]
        if spec.effective_until is not None:
            end_dates.append(spec.effective_until)
        return min(end_dates, default=None)

    def resolve_alias(
        self, namespace: str, symbol: str, *, as_of: str | datetime
    ) -> FuturesContractSpec:
        """Resolve a source-scoped alias against each contract's selected version."""
        cutoff = _utc(as_of, "as_of")
        matches = [
            spec
            for contract in self._aliases.get((namespace, symbol), ())
            if (spec := self._known_contract(contract, cutoff)) is not None
            and spec.aliases.get(namespace) == symbol
        ]
        if not matches:
            raise LookupError(f"No known futures alias {namespace}:{symbol} at {cutoff}")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous futures alias {namespace}:{symbol} at {cutoff}")
        return matches[0]

    def contracts_for_root(
        self, venue: str, root: str, *, as_of: str | datetime
    ) -> tuple[FuturesContractSpec, ...]:
        """List known specs in expiry order, including terms for expired positions."""
        cutoff = _utc(as_of, "as_of")
        return tuple(
            row
            for key in sorted(self._contracts)
            if (key.venue, key.root) == (venue, root)
            and (row := self._known_contract(key, cutoff)) is not None
        )

    def session(
        self, calendar: str, session_date: date, *, as_of: str | datetime
    ) -> FuturesSession:
        """Return the newest known session version for a venue-local trade date."""
        cutoff = _utc(as_of, "as_of")
        visible = (
            row
            for row in self._sessions.get((calendar, session_date), ())
            if row.available_at <= cutoff
        )
        latest = max(visible, key=lambda row: row.available_at, default=None)
        if latest is None:
            raise LookupError(f"No known session for {calendar} on {session_date} at {cutoff}")
        return latest
