"""
Team roster utilities to map players to team tricodes for today's games.

Primary: nba_api commonteamroster for current season
Fallback: ESPN depth charts page scrape (lightweight)
"""

import logging
from typing import Dict, List, Tuple
from datetime import datetime

import requests
from bs4 import BeautifulSoup

from nba_api.stats.static import teams as static_teams
from nba_api.stats.endpoints import commonteamroster

logger = logging.getLogger(__name__)


def _season_str_for_today() -> str:
    now = datetime.now()
    start_year = now.year if now.month >= 8 else now.year - 1
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def _tricode_to_team_id_map() -> Dict[str, int]:
    out: Dict[str, int] = {}
    try:
        for t in static_teams.get_teams():
            tri = t.get('abbreviation')
            tid = t.get('id')
            if tri and tid:
                out[tri] = tid
    except Exception as e:
        logger.warning(f"Failed to build tricode->team_id map: {e}")
    return out


def fetch_team_roster_tricode(tricode: str, season: str = None) -> List[str]:
    """
    Return list of player full names on the roster for the given tricode.
    """
    players: List[str] = []
    season = season or _season_str_for_today()
    try:
        tri_to_id = _tricode_to_team_id_map()
        team_id = tri_to_id.get(tricode)
        if not team_id:
            return players
        resp = commonteamroster.CommonTeamRoster(team_id=team_id, season=season)
        df = resp.get_data_frames()[0]
        name_col = 'PLAYER' if 'PLAYER' in df.columns else 'PLAYER_NAME'
        if name_col in df.columns:
            for n in df[name_col].dropna().tolist():
                players.append(str(n).strip())
        return players
    except Exception as e:
        logger.warning(f"Roster fetch failed for {tricode}: {e}")
    return players


def scrape_espn_depth_chart(tricode: str) -> List[str]:
    """
    Attempt to scrape ESPN depth chart for a team as a fallback.
    """
    names: List[str] = []
    try:
        url = f"https://www.espn.com/nba/team/depth/_/name/{tricode.lower()}"
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=12)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, 'html.parser')
        for a in soup.find_all('a'):
            txt = a.get_text(strip=True)
            if txt and ' ' in txt and len(txt) <= 30:
                # crude filter: looks like a player name
                names.append(txt)
        # de-dup
        names = list(dict.fromkeys(names))
    except Exception:
        pass
    return names


def get_rosters_for_games(todays_games: List[Dict[str, str]]) -> Dict[str, str]:
    """
    Build a map of player full name -> team tricode for all teams in today's games.
    """
    player_to_tri: Dict[str, str] = {}
    seen: set = set()
    for g in todays_games:
        for key in ('homeTri', 'awayTri'):
            tri = g.get(key)
            if not tri or tri in seen:
                continue
            seen.add(tri)
            names = fetch_team_roster_tricode(tri)
            if not names:
                names = scrape_espn_depth_chart(tri)
            for n in names:
                player_to_tri[n] = tri
    logger.info(f"Built roster map for {len(seen)} teams, {len(player_to_tri)} players")
    return player_to_tri


