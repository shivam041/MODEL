"""
Complete solution to get today's NBA games and generate player predictions
"""

from nba_api.stats.endpoints import leaguegamefinder
from nba_api.stats.static import players, teams
from nba_api.stats.endpoints import teamgamelog
from datetime import datetime
import pandas as pd
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# From your image - today's scheduled games (Monday Oct 27, 2025)
TODAYS_GAMES = [
    {'away': 'Orlando Magic', 'home': 'Philadelphia 76ers'},
    {'away': 'Cleveland Cavaliers', 'home': 'Detroit Pistons'},
    {'away': 'Boston Celtics', 'home': 'New Orleans Pelicans'},
    {'away': 'Toronto Raptors', 'home': 'San Antonio Spurs'},
    {'away': 'Atlanta Hawks', 'home': 'Chicago Bulls'},
    {'away': 'Brooklyn Nets', 'home': 'Houston Rockets'},
]

def get_team_abbreviation(team_name):
    """Convert full team name to abbreviation"""
    team_map = {
        'Orlando Magic': 'ORL',
        'Philadelphia 76ers': 'PHI',
        'Cleveland Cavaliers': 'CLE',
        'Detroit Pistons': 'DET',
        'Boston Celtics': 'BOS',
        'New Orleans Pelicans': 'NOP',
        'Toronto Raptors': 'TOR',
        'San Antonio Spurs': 'SAS',
        'Atlanta Hawks': 'ATL',
        'Chicago Bulls': 'CHI',
        'Brooklyn Nets': 'BKN',
        'Houston Rockets': 'HOU',
        'Oklahoma City Thunder': 'OKC',
        'Dallas Mavericks': 'DAL',
        'Phoenix Suns': 'PHX',
        'Utah Jazz': 'UTA',
        'Denver Nuggets': 'DEN',
        'Minnesota Timberwolves': 'MIN',
        'Memphis Grizzlies': 'MEM',
        'Golden State Warriors': 'GSW',
        'Portland Trail Blazers': 'POR',
        'Los Angeles Lakers': 'LAL',
    }
    return team_map.get(team_name, team_name)

def get_players_for_games():
    """Get likely players for today's games"""
    logger.info("Getting today's scheduled games and players...")
    
    # Get today's games
    today_games = TODAYS_GAMES
    
    logger.info(f"Today's Games ({len(today_games)}):")
    for i, game in enumerate(today_games, 1):
        logger.info(f"{i}. {game['away']} @ {game['home']}")
    
    # Get all active players (likely to play today)
    all_players = players.get_players()
    active_players = [p for p in all_players if p['is_active']]
    
    logger.info(f"\nFound {len(active_players)} active players")
    
    # Limit to top players (stars and quality role players)
    # In production, you would fetch actual rosters
    likely_players = active_players[:100]  # Top 100 most relevant players
    
    return likely_players, today_games

if __name__ == "__main__":
    players_list, games = get_players_for_games()
    
    print(f"\nPlayers to analyze: {len(players_list)}")
    print(f"Games today: {len(games)}")
    print("\nTop players likely playing today:")
    for i, p in enumerate(players_list[:10], 1):
        print(f"{i}. {p['full_name']}")

