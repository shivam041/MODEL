"""
Get today's NBA schedule using direct API approach
"""

import requests
from datetime import datetime

def get_todays_schedule():
    """Get today's NBA games schedule"""
    today = datetime.now()
    date_str = today.strftime('%Y%m%d')
    
    # Direct NBA API endpoint
    url = f"https://statsapi.mlb.com/api/v1/schedule/games/?sportId=1&date={date_str}"
    
    # Try NBA official scoreboard
    nba_url = "https://stats.nba.com/stats/scoreboard/"
    
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            'Referer': 'https://www.nba.com/'
        }
        
        # Try NBA scoreboard API
        params = {
            'GameDate': today.strftime('%m/%d/%Y'),
            'LeagueID': '00',
            'DayOffset': '0'
        }
        
        response = requests.get(nba_url, headers=headers, params=params, timeout=10)
        
        print(f"Response status: {response.status_code}")
        print(f"Response headers: {dict(response.headers)}")
        print(f"\nResponse text (first 500 chars):\n{response.text[:500]}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"\nJSON keys: {data.keys() if isinstance(data, dict) else 'Not a dict'}")
            return data
        
    except Exception as e:
        print(f"Error fetching schedule: {e}")
    
    return None

if __name__ == "__main__":
    schedule = get_todays_schedule()

