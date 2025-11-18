"""
Schedule utilities: fetch today's NBA games for the current season
Primary source: NBA CDN season schedule JSON (reliable, no auth)
Fallback: empty list
"""

import requests
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Optional
import logging

logger = logging.getLogger(__name__)


NBA_CDN_SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json"
# Live day scoreboard (most reliable for today's slate)
NBA_TODAY_SCOREBOARD_URL = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
# Date-specific live scoreboard (try first when a date is provided)
NBA_DATE_SCOREBOARD_FMT = "https://cdn.nba.com/static/json/liveData/scoreboard/scoreboard_{datestr}.json"

# ESPN public JSON (robust and ET-aware)
ESPN_SCOREBOARD_FMT = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={datestr}"


def normalize_team_name(name: str) -> str:
    """Return a normalized team name (full name)."""
    return (name or "").strip()


def _format_date_et(date_str: Optional[str]) -> str:
    if date_str:
        return date_str
    return datetime.now(ZoneInfo("US/Eastern")).strftime('%Y-%m-%d')


def get_games_for_date(date_str: Optional[str] = None):
    """
    Return list of games for the given ET date (YYYY-MM-DD).
    Each item: { 'gameId', 'homeTeam', 'awayTeam', 'tipoffZ' }
    """
    et_date = _format_date_et(date_str)
    yyyymmdd = et_date.replace('-', '')

    # First try ESPN public JSON (reliable)
    try:
        yyyymmdd = et_date.replace('-', '')
        espn_url = ESPN_SCOREBOARD_FMT.format(datestr=yyyymmdd)
        r = requests.get(espn_url, timeout=15, headers={'User-Agent': 'Mozilla/5.0'})
        if r.status_code == 200:
            data = r.json()
            events = data.get('events', []) or []
            games = []
            for ev in events:
                comps = (ev.get('competitions', []) or [{}])[0].get('competitors', [])
                if len(comps) < 2:
                    continue
                home = next((c for c in comps if c.get('homeAway') == 'home'), comps[0])
                away = next((c for c in comps if c.get('homeAway') == 'away'), comps[1])
                dt_et = None
                try:
                    dt_utc = datetime.fromisoformat(ev.get('date', '').replace('Z', '+00:00'))
                    dt_et = dt_utc.astimezone(ZoneInfo('US/Eastern'))
                except Exception:
                    pass
                games.append({
                    'gameId': ev.get('id'),
                    'homeTeam': normalize_team_name(home.get('team', {}).get('displayName', '')),
                    'awayTeam': normalize_team_name(away.get('team', {}).get('displayName', '')),
                    'homeTricode': home.get('team', {}).get('abbreviation', ''),
                    'awayTricode': away.get('team', {}).get('abbreviation', ''),
                    'tipoffZ': dt_et.isoformat() if dt_et else ev.get('date', ''),
                })
            if games:
                logger.info(f"Fetched {len(games)} games from ESPN for {et_date}")
                return games
    except Exception as e:
        logger.warning(f"ESPN fetch failed, trying NBA feeds: {e}")

    # Next try the live date-specific scoreboard
    def _filter_to_et(glist):
        out = []
        for g in glist:
            # Prefer explicit UTC field, fallback to any ISO-like time field
            utc = (
                g.get('gameTimeUTC') or g.get('gameDateTimeUTC') or g.get('gameUtc') or g.get('gameEt') or ''
            )
            try:
                s = utc.replace('Z', '+00:00')
                dt_utc = datetime.fromisoformat(s)
                dt_et = dt_utc.astimezone(ZoneInfo('US/Eastern'))
                if dt_et.strftime('%Y-%m-%d') == et_date:
                    out.append(g)
            except Exception:
                # If time cannot parse, keep it (better to include than miss)
                out.append(g)
        return out

    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            'Referer': 'https://www.nba.com/'
        }
        url = NBA_DATE_SCOREBOARD_FMT.format(datestr=yyyymmdd)
        r = requests.get(url, headers=headers, timeout=15)
        if r.status_code == 200:
            data = r.json()
            games_raw = (data.get('scoreboard', {}) or {}).get('games', []) or []
            games_raw = _filter_to_et(games_raw)
            games = []
            for g in games_raw:
                games.append({
                    'gameId': g.get('gameId'),
                    'homeTeam': normalize_team_name(g.get('homeTeam', {}).get('teamName', '')),
                    'awayTeam': normalize_team_name(g.get('awayTeam', {}).get('teamName', '')),
                    'homeTricode': g.get('homeTeam', {}).get('teamTricode', ''),
                    'awayTricode': g.get('awayTeam', {}).get('teamTricode', ''),
                    'tipoffZ': g.get('gameTimeUTC') or g.get('gameDateTimeUTC') or g.get('gameEt') or g.get('gameStatusText', ''),
                })
            if games:
                logger.info(f"Fetched {len(games)} games from live scoreboard for {et_date}")
                return games
    except Exception as e:
        logger.warning(f"Date scoreboard fetch failed, will try today fallback: {e}")

    # If date is today ET, try the 'todaysScoreboard' endpoint
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            'Referer': 'https://www.nba.com/'
        }
        r = requests.get(NBA_TODAY_SCOREBOARD_URL, headers=headers, timeout=15)
        r.raise_for_status()
        data = r.json()
        games_raw = (data.get('scoreboard', {}) or {}).get('games', []) or []
        games_raw = _filter_to_et(games_raw)
        games = []
        for g in games_raw:
            games.append({
                'gameId': g.get('gameId'),
                'homeTeam': normalize_team_name(g.get('homeTeam', {}).get('teamName', '')),
                'awayTeam': normalize_team_name(g.get('awayTeam', {}).get('teamName', '')),
                'homeTricode': g.get('homeTeam', {}).get('teamTricode', ''),
                'awayTricode': g.get('awayTeam', {}).get('teamTricode', ''),
                'tipoffZ': g.get('gameTimeUTC') or g.get('gameDateTimeUTC') or g.get('gameEt') or g.get('gameStatusText', ''),
            })
        if games:
            logger.info(f"Fetched {len(games)} games from live scoreboard (today ET)")
            return games
    except Exception as e:
        logger.warning(f"Live scoreboard fetch failed, will fallback: {e}")

    # Fallback: full season schedule JSON (filter by UTC today)
    try:
        resp = requests.get(NBA_CDN_SCHEDULE_URL, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        games = []
        today_str = et_date
        league_schedule = data.get('leagueSchedule', {})
        for gd in league_schedule.get('gameDates', []) or []:
            if gd.get('gameDate', '')[:10] != today_str:
                continue
            for g in gd.get('games', []) or []:
                games.append({
                    'gameId': g.get('gameId'),
                    'homeTeam': normalize_team_name(g.get('homeTeam', {}).get('teamName', '')),
                    'awayTeam': normalize_team_name(g.get('awayTeam', {}).get('teamName', '')),
                    'homeTricode': g.get('homeTeam', {}).get('teamTricode', ''),
                    'awayTricode': g.get('awayTeam', {}).get('teamTricode', ''),
                    'tipoffZ': g.get('gameDateTimeUTC', ''),
                })
        logger.info(f"Fetched {len(games)} games from season schedule for {today_str}")
        return games
    except Exception as e:
        logger.warning(f"Failed to fetch schedule from season JSON: {e}")
        return []


def get_todays_games():
    """Convenience wrapper for today's ET date."""
    return get_games_for_date(None)


if __name__ == "__main__":
    import json
    games = get_todays_games()
    print(json.dumps(games[:10], indent=2))


