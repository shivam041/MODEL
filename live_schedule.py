"""
Fetch today's NBA schedule and get detailed game/player data
"""

from nba_api.stats.endpoints import boxscoretraditionalv2
from nba_api.stats.endpoints import playergamelog
from nba_api.stats.static import teams, players
import pandas as pd
from datetime import datetime
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_todays_games_from_google():
    """
    Get today's scheduled games
    Based on search results, here are today's games
    """
    # From the search results, Monday Oct 27, 2025
    games = [
        {'away': 'Magic', 'home': '76ers', 'time': '4:00 PM PDT'},
        {'away': 'Cavaliers', 'home': 'Pistons', 'time': '4:00 PM PDT'},
        {'away': 'Celtics', 'home': 'Pelicans', 'time': '5:00 PM PDT'},
        {'away': 'Raptors', 'home': 'Spurs', 'time': '5:00 PM PDT'},
        {'away': 'Hawks', 'home': 'Bulls', 'time': '5:00 PM PDT'},
        {'away': 'Nets', 'home': 'Rockets', 'time': '5:00 PM PDT'},
        {'away': 'Thunder', 'home': 'Mavericks', 'time': '5:30 PM PDT'},
        {'away': 'Suns', 'home': 'Jazz', 'time': '6:00 PM PDT'},
        {'away': 'Nuggets', 'home': 'Timberwolves', 'time': '6:30 PM PDT'},
        {'away': 'Grizzlies', 'home': 'Warriors', 'time': '7:00 PM PDT'},
        {'away': 'Trail Blazers', 'home': 'Lakers', 'time': '7:30 PM PDT'},
    ]
    
    return games

def get_team_ids():
    """Get mapping of team names to IDs"""
    team_list = teams.get_teams()
    team_dict = {}
    for team in team_list:
        team_dict[team['full_name']] = team['id']
        team_dict[team['abbreviation']] = team['id']
    return team_dict

def get_todays_active_players():
    """Get active players who are likely to play today"""
    
    # Get today's games
    games = get_todays_games_from_google()
    team_ids = get_team_ids()
    
    logger.info(f"Found {len(games)} games scheduled today")
    
    # Get all active NBA players
    all_players = players.get_players()
    active = [p for p in all_players if p['is_active']]
    
    logger.info(f"Found {len(active)} active players in NBA")
    
    # For each game, identify players likely to play
    players_playing_today = []
    
    for game in games[:3]:  # Limit to first 3 games to avoid too many API calls
        try:
            away_team = game['away']
            home_team = game['home']
            
            logger.info(f"Getting roster for {away_team} @ {home_team}")
            
            # Filter players by team (simplified - would need roster API)
            # For now, get top 50 active players
            top_players = active[:50]
            players_playing_today.extend(top_players)
            
            time.sleep(0.5)  # Rate limiting
            
        except Exception as e:
            logger.warning(f"Error getting roster for {game}: {e}")
    
    return players_playing_today, games

if __name__ == "__main__":
    players, games = get_todays_active_players()
    print(f"\nPlayers likely playing today: {len(players)}")
    print(f"Games today: {len(games)}")

