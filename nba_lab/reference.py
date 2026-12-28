"""Canonical NBA team crosswalk, verified arena coordinates, altitude, timezone, and travel math."""
from __future__ import annotations

import math
import re
import unicodedata
from datetime import datetime
from zoneinfo import ZoneInfo

# (team_id, abbr, full_name, arena_name, lat, lon, altitude_m, tz, aliases)
NBA_TEAMS: list[tuple[str, str, str, str, float, float, float, str, list[str]]] = [
    ("1610612737", "ATL", "Atlanta Hawks", "State Farm Arena", 33.7573, -84.3963, 320.0, "America/New_York", ["atl", "atlanta", "atlanta hawks", "hawks", "philips arena"]),
    ("1610612738", "BOS", "Boston Celtics", "TD Garden", 42.3662, -71.0621, 6.0, "America/New_York", ["bos", "boston", "boston celtics", "celtics"]),
    ("1610612751", "BKN", "Brooklyn Nets", "Barclays Center", 40.6826, -73.9754, 15.0, "America/New_York", ["bkn", "brk", "nj", "njn", "brooklyn", "brooklyn nets", "nets", "new jersey"]),
    ("1610612766", "CHA", "Charlotte Hornets", "Spectrum Center", 35.2251, -80.8392, 232.0, "America/New_York", ["cha", "cho", "chh", "charlotte", "charlotte hornets", "hornets", "bobcats"]),
    ("1610612741", "CHI", "Chicago Bulls", "United Center", 41.8807, -87.6742, 182.0, "America/Chicago", ["chi", "chicago", "chicago bulls", "bulls"]),
    ("1610612739", "CLE", "Cleveland Cavaliers", "Rocket Mortgage FieldHouse", 41.4965, -81.6882, 200.0, "America/New_York", ["cle", "cleveland", "cleveland cavaliers", "cavaliers", "cavs", "quicken loans arena"]),
    ("1610612742", "DAL", "Dallas Mavericks", "American Airlines Center", 32.7905, -96.8103, 131.0, "America/Chicago", ["dal", "dallas", "dallas mavericks", "mavericks", "mavs"]),
    ("1610612743", "DEN", "Denver Nuggets", "Ball Arena", 39.7487, -105.0077, 1609.0, "America/Denver", ["den", "denver", "denver nuggets", "nuggets", "pepsi center"]),
    ("1610612765", "DET", "Detroit Pistons", "Little Caesars Arena", 42.3411, -83.0553, 183.0, "America/Detroit", ["det", "detroit", "detroit pistons", "pistons"]),
    ("1610612744", "GSW", "Golden State Warriors", "Chase Center", 37.7680, -122.3877, 5.0, "America/Los_Angeles", ["gsw", "gs", "golden state", "golden state warriors", "warriors", "oracle arena"]),
    ("1610612745", "HOU", "Houston Rockets", "Toyota Center", 29.7508, -95.3621, 15.0, "America/Chicago", ["hou", "houston", "houston rockets", "rockets"]),
    ("1610612754", "IND", "Indiana Pacers", "Gainbridge Fieldhouse", 39.7640, -86.1555, 218.0, "America/Indiana/Indianapolis", ["ind", "indiana", "indiana pacers", "pacers", "bankers life fieldhouse"]),
    ("1610612746", "LAC", "Los Angeles Clippers", "Intuit Dome", 33.9446, -118.3428, 40.0, "America/Los_Angeles", ["lac", "la clippers", "l.a. clippers", "los angeles clippers", "clippers"]),
    ("1610612747", "LAL", "Los Angeles Lakers", "Crypto.com Arena", 34.0430, -118.2673, 87.0, "America/Los_Angeles", ["lal", "la lakers", "l.a. lakers", "los angeles lakers", "lakers", "staples center"]),
    ("1610612763", "MEM", "Memphis Grizzlies", "FedExForum", 35.1381, -90.0506, 81.0, "America/Chicago", ["mem", "memphis", "memphis grizzlies", "grizzlies"]),
    ("1610612748", "MIA", "Miami Heat", "Kaseya Center", 25.7814, -80.1870, 2.0, "America/New_York", ["mia", "miami", "miami heat", "heat", "ftx arena", "american airlines arena"]),
    ("1610612749", "MIL", "Milwaukee Bucks", "Fiserv Forum", 43.0451, -87.9172, 188.0, "America/Chicago", ["mil", "milwaukee", "milwaukee bucks", "bucks"]),
    ("1610612750", "MIN", "Minnesota Timberwolves", "Target Center", 44.9795, -93.2761, 253.0, "America/Chicago", ["min", "minnesota", "minnesota timberwolves", "timberwolves", "wolves"]),
    ("1610612740", "NOP", "New Orleans Pelicans", "Smoothie King Center", 29.9490, -90.0821, 2.0, "America/Chicago", ["nop", "no", "noh", "new orleans", "new orleans pelicans", "pelicans"]),
    ("1610612752", "NYK", "New York Knicks", "Madison Square Garden", 40.7505, -73.9934, 10.0, "America/New_York", ["nyk", "ny", "new york", "new york knicks", "knicks"]),
    ("1610612760", "OKC", "Oklahoma City Thunder", "Paycom Center", 35.4634, -97.5151, 366.0, "America/Chicago", ["okc", "oklahoma city", "oklahoma city thunder", "thunder", "chesapeake energy arena"]),
    ("1610612753", "ORL", "Orlando Magic", "Kia Center", 28.5392, -81.3839, 25.0, "America/New_York", ["orl", "orlando", "orlando magic", "magic", "amway center"]),
    ("1610612755", "PHI", "Philadelphia 76ers", "Wells Fargo Center", 39.9012, -75.1720, 12.0, "America/New_York", ["phi", "phl", "philadelphia", "philadelphia 76ers", "76ers", "sixers"]),
    ("1610612756", "PHX", "Phoenix Suns", "Footprint Center", 33.4457, -112.0712, 331.0, "America/Phoenix", ["phx", "pho", "phoenix", "phoenix suns", "suns", "phx arena", "talking stick resort arena"]),
    ("1610612757", "POR", "Portland Trail Blazers", "Moda Center", 45.5316, -122.6668, 15.0, "America/Los_Angeles", ["por", "portland", "portland trail blazers", "trail blazers", "blazers"]),
    ("1610612758", "SAC", "Sacramento Kings", "Golden 1 Center", 38.5802, -121.4997, 9.0, "America/Los_Angeles", ["sac", "sacramento", "sacramento kings", "kings"]),
    ("1610612759", "SAS", "San Antonio Spurs", "Frost Bank Center", 29.4270, -98.4375, 198.0, "America/Chicago", ["sas", "sa", "san antonio", "san antonio spurs", "spurs", "at&t center"]),
    ("1610612761", "TOR", "Toronto Raptors", "Scotiabank Arena", 43.6435, -79.3791, 76.0, "America/Toronto", ["tor", "toronto", "toronto raptors", "raptors", "air canada centre"]),
    ("1610612762", "UTA", "Utah Jazz", "Delta Center", 40.7683, -111.9011, 1288.0, "America/Denver", ["uta", "utah", "utah jazz", "jazz", "vivint arena"]),
    ("1610612764", "WAS", "Washington Wizards", "Capital One Arena", 38.8981, -77.0209, 8.0, "America/New_York", ["was", "wsh", "washington", "washington wizards", "wizards"]),
]

# Additional neutral / international / alternate venues seen in NBA schedules.
EXTRA_VENUES: dict[str, tuple[float, float, float, str]] = {
    "crypto.com arena": (34.0430, -118.2673, 87.0, "America/Los_Angeles"),
    "staples center": (34.0430, -118.2673, 87.0, "America/Los_Angeles"),
    "intuit dome": (33.9446, -118.3428, 40.0, "America/Los_Angeles"),
    "amway center": (28.5392, -81.3839, 25.0, "America/New_York"),
    "kia center": (28.5392, -81.3839, 25.0, "America/New_York"),
    "at&t center": (29.4270, -98.4375, 198.0, "America/Chicago"),
    "frost bank center": (29.4270, -98.4375, 198.0, "America/Chicago"),
    "ftx arena": (25.7814, -80.1870, 2.0, "America/New_York"),
    "kaseya center": (25.7814, -80.1870, 2.0, "America/New_York"),
    "footprint center": (33.4457, -112.0712, 331.0, "America/Phoenix"),
    "phx arena": (33.4457, -112.0712, 331.0, "America/Phoenix"),
    "mortgage matchup center": (33.4457, -112.0712, 331.0, "America/Phoenix"),
    "vivint arena": (40.7683, -111.9011, 1288.0, "America/Denver"),
    "delta center": (40.7683, -111.9011, 1288.0, "America/Denver"),
    "t-mobile arena": (36.1029, -115.1785, 610.0, "America/Los_Angeles"),
    "arena cdmx": (19.4969, -99.1763, 2240.0, "America/Mexico_City"),
    "accor arena": (48.8386, 2.3785, 35.0, "Europe/Paris"),
    "etihad arena": (24.4622, 54.6020, 5.0, "Asia/Dubai"),
    "o2 arena": (51.5030, 0.0032, 6.0, "Europe/London"),
    "moody center": (30.2809, -97.7310, 149.0, "America/Chicago"),
    "climate pledge arena": (47.6221, -122.3540, 28.0, "America/Los_Angeles"),
    "amalie arena": (27.9427, -82.4518, 4.0, "America/New_York"),
    "alamodome": (29.4169, -98.4788, 198.0, "America/Chicago"),
    "rocket arena": (41.4965, -81.6882, 200.0, "America/New_York"),
    "rocket mortgage fieldhouse": (41.4965, -81.6882, 200.0, "America/New_York"),
    "smoothie king center": (29.9490, -90.0821, 2.0, "America/Chicago"),
}

TEAM_ALIAS_TO_ID: dict[str, str] = {}
TEAM_ID_TO_GEO: dict[str, tuple[float, float, float, str]] = {}
TEAM_ID_TO_ABBR: dict[str, str] = {}
ARENA_TO_GEO: dict[str, tuple[float, float, float, str]] = dict(EXTRA_VENUES)

for _tid, _abbr, _name, _arena, _lat, _lon, _alt, _tz, _aliases in NBA_TEAMS:
    TEAM_ID_TO_GEO[_tid] = (_lat, _lon, _alt, _tz)
    TEAM_ID_TO_ABBR[_tid] = _abbr
    TEAM_ALIAS_TO_ID[_tid] = _tid
    TEAM_ALIAS_TO_ID[_abbr.lower()] = _tid
    TEAM_ALIAS_TO_ID[_name.lower()] = _tid
    for _al in _aliases:
        TEAM_ALIAS_TO_ID[_al.lower()] = _tid
    ARENA_TO_GEO[_arena.strip().lower()] = (_lat, _lon, _alt, _tz)


def resolve_team_id(token: str | None) -> str | None:
    if not token:
        return None
    clean = str(token).strip().lower()
    if clean in TEAM_ALIAS_TO_ID:
        return TEAM_ALIAS_TO_ID[clean]
    # Handle "Boston" or "LA" variants cleanly
    for k, v in TEAM_ALIAS_TO_ID.items():
        if len(clean) >= 4 and clean == k:
            return v
    return None


def resolve_venue_geo(arena_name: str | None, fallback_team_id: str | None = None) -> tuple[float | None, float | None, float | None, str | None]:
    if arena_name:
        key = arena_name.strip().lower()
        if key in ARENA_TO_GEO:
            return ARENA_TO_GEO[key]
        for k, geo in ARENA_TO_GEO.items():
            if k in key or key in k:
                return geo
    if fallback_team_id and fallback_team_id in TEAM_ID_TO_GEO:
        return TEAM_ID_TO_GEO[fallback_team_id]
    return (None, None, None, None)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def tz_offset_hours(tz_name: str, at_utc: datetime) -> float:
    if not isinstance(tz_name, str) or not tz_name:
        return 0.0
    offset = at_utc.astimezone(ZoneInfo(tz_name)).utcoffset()
    return offset.total_seconds() / 3600.0 if offset is not None else 0.0


_PLAYER_SUFFIX_RE = re.compile(r"\b(?:jr|sr|ii|iii|iv|v)\.?$", flags=re.IGNORECASE)
_FIRST_NAME_ALIASES = {
    "alexandre": "alex",
    "nicolas": "nic",
    "cameron": "cam",
    "benjamin": "ben",
    "carlton": "bub",
}


def ascii_fold(text: str | None) -> str:
    """Fold Unicode diacritics cleanly to ASCII lowercase for cross-source matching."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_player_name(name: str | None) -> str:
    """Canonicalize 'Last, First', Unicode diacritics, punctuation, and suffixes ('Jr.', 'II', etc.)."""
    if not name:
        return ""
    s = ascii_fold(str(name).strip())
    if "," in s:
        parts = [p.strip() for p in s.split(",", 1)]
        s = f"{parts[1]} {parts[0]}"
    s = s.replace(".", " ").replace("'", "").replace("\u2019", "").replace("-", " ")
    tokens = [tok.lower() for tok in s.split() if tok]
    if tokens and _PLAYER_SUFFIX_RE.match(tokens[-1]):
        tokens.pop()
    if tokens and tokens[0] in _FIRST_NAME_ALIASES:
        tokens[0] = _FIRST_NAME_ALIASES[tokens[0]]
    return " ".join(tokens)
