"""
Data collection module for NBA points prediction model
Fetches data from NBA API
"""

from nba_api.stats.endpoints import playergamelog, teamgamelogs, leaguedashplayerstats
from nba_api.stats.endpoints.scoreboard import Scoreboard
from nba_api.stats.static import players, teams
import requests
import pandas as pd
import time
from datetime import datetime, timedelta
import logging
from tqdm import tqdm

import config
from utils import ensure_dir, save_data, setup_logging

logger = setup_logging()

def get_season_year(season_str):
    """Convert season string like '2019-20' to year for API"""
    return int(season_str[:4])

def get_all_players():
    """Get list of all NBA players"""
    logger.info("Fetching all NBA players...")
    player_list = players.get_players()
    active_players = [p for p in player_list if p['is_active']]
    logger.info(f"Found {len(active_players)} active players")
    return active_players

def get_player_game_log(player_id, season, retry_delay=5, max_retries=3):
    """
    Fetch game log for a specific player and season
    """
    for attempt in range(max_retries):
        try:
            gamelog = playergamelog.PlayerGameLog(player_id=player_id, season=season)
            df = gamelog.get_data_frames()[0]
            time.sleep(0.5)  # Rate limiting
            return df
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1} failed for player {player_id}: {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
            else:
                logger.error(f"Failed to fetch data for player {player_id} after {max_retries} attempts")
                return None

def collect_season_data(season):
    """
    Collect game logs for all players in a given season
    """
    logger.info(f"Collecting data for season {season}...")
    
    player_list = get_all_players()
    all_game_logs = []
    
    for player in tqdm(player_list, desc=f"Season {season}"):
        player_id = player['id']
        df = get_player_game_log(player_id, season)
        
        if df is not None and not df.empty:
            df['PLAYER_ID'] = player_id
            df['PLAYER_NAME'] = player['full_name']
            df['SEASON'] = season
            all_game_logs.append(df)
    
    if all_game_logs:
        combined_df = pd.concat(all_game_logs, ignore_index=True)
        return combined_df
    else:
        logger.warning(f"No data collected for season {season}")
        return pd.DataFrame()

def get_team_stats_by_season(season):
    """
    Fetch team stats for a given season
    """
    logger.info(f"Collecting team stats for season {season}...")
    
    try:
        teamstats = teamgamelogs.TeamGameLogs(
            season_nullable=season,
            season_type_nullable="Regular Season"
        )
        
        df = teamstats.get_data_frames()[0]
        logger.info(f"Collected team stats for {len(df)} games")
        
        # Add season column
        df['SEASON'] = season
        
        return df
    
    except Exception as e:
        logger.error(f"Error collecting team stats for {season}: {e}")
        return pd.DataFrame()

def fetch_current_day_games():
    """Fetch today's scheduled games"""
    logger.info("Fetching today's scheduled games...")
    
    try:
        # Get today's date
        today = datetime.now().strftime('%m/%d/%Y')
        
        # Use Scoreboard endpoint
        scoreboard = Scoreboard(day_offset=0, game_date=today)
        
        # Get game info
        game_header = scoreboard.get_data_frames()[0]  # GameHeader
        
        if not game_header.empty:
            logger.info(f"Found {len(game_header)} games scheduled for today")
            return game_header
        else:
            logger.info("No games scheduled for today")
            return pd.DataFrame()
    
    except Exception as e:
        logger.warning(f"Could not fetch today's games: {e}")
        logger.info("Using historical data for predictions")
        return pd.DataFrame()

def get_team_roster(team_id, season='2024-25'):
    """Get current team roster"""
    try:
        team_roster = playergamelog.TeamPlayers(team_id)
        return team_roster.get_data_frames()
    except Exception as e:
        logger.warning(f"Could not fetch roster for team {team_id}: {e}")
        return []
    
def fetch_todays_games_and_rosters():
    """Fetch today's games and get rosters for teams playing"""
    logger.info("Fetching today's games and team rosters...")
    
    today_games = fetch_current_day_games()
    
    if today_games.empty:
        logger.info("No games scheduled for today")
        return pd.DataFrame()
    
    # This is a simplified version
    # In production, you would:
    # 1. Extract team IDs from games
    # 2. Get rosters for each team
    # 3. Fetch recent stats for each player
    # 4. Return ready-to-predict data
    
    logger.info(f"Found {len(today_games)} games today")
    logger.info("Gathering player data from rosters...")
    
    # For now, return the game information
    return today_games

def collect_all_seasons(seasons=None):
    """
    Collect data for multiple seasons
    
    Args:
        seasons: List of season strings (e.g., ['2019-20', '2020-21'])
                If None, uses config settings
    """
    if seasons is None:
        # Generate seasons list from config
        seasons = []
        start_year = int(config.START_SEASON[:4])
        
        for i in range(config.SEASONS_TO_COLLECT):
            year = start_year + i
            next_year = (start_year + i + 1) % 100
            season_str = f"{year}-{next_year:02d}"
            seasons.append(season_str)
    
    logger.info(f"Collecting data for {len(seasons)} seasons: {seasons}")
    
    ensure_dir(config.RAW_DATA_DIR)
    
    all_player_logs = []
    all_team_logs = []
    
    for season in seasons:
        # Collect player game logs
        player_data = collect_season_data(season)
        if not player_data.empty:
            all_player_logs.append(player_data)
            # Save individual season data
            player_file = f"{config.RAW_DATA_DIR}/player_games_{season}.csv"
            save_data(player_data, player_file)
        
        # Collect team statistics
        team_data = get_team_stats_by_season(season)
        if not team_data.empty:
            all_team_logs.append(team_data)
            # Save individual season data
            team_file = f"{config.RAW_DATA_DIR}/team_games_{season}.csv"
            save_data(team_data, team_file)
    
    # Save combined datasets
    if all_player_logs:
        combined_players = pd.concat(all_player_logs, ignore_index=True)
        save_data(combined_players, f"{config.RAW_DATA_DIR}/all_player_games.csv")
        logger.info(f"Saved combined player data: {len(combined_players)} records")
    
    if all_team_logs:
        combined_teams = pd.concat(all_team_logs, ignore_index=True)
        save_data(combined_teams, f"{config.RAW_DATA_DIR}/all_team_games.csv")
        logger.info(f"Saved combined team data: {len(combined_teams)} records")
    
    logger.info("Data collection complete!")

if __name__ == "__main__":
    collect_all_seasons()

