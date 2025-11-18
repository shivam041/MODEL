"""
Injury and actives ingestion from official NBA endpoints (CDN)

Primary:
  - https://cdn.nba.com/static/json/inactives.json

Returns game-day inactives and (when available) expected starters.
Maps to standard statuses: OUT / QUESTIONABLE / PROBABLE / AVAILABLE.

Note: This endpoint updates closer to tip-off. Provide graceful fallbacks.
"""

import requests
from datetime import datetime
import logging
from typing import Dict, List, Set, Tuple, Optional
import re
from bs4 import BeautifulSoup
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

NBA_INACTIVES_URL = "https://cdn.nba.com/static/json/inactives.json"
NBA_INJURY_REPORT_URL = "https://cdn.nba.com/static/json/liveData/injury/injuryReport_00.json"

# ESPN injury page (primary scraping source)
ESPN_INJURY_URL = "https://www.espn.com/nba/injuries"

# NBA PDF injury reports
NBA_PDF_BASE_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{datestr}_{time}.pdf"

# Rotowire injury page (web scraping fallback)
ROTOWIRE_INJURY_URL = "https://www.rotowire.com/basketball/nba-injury-report.php"


def _safe_lower(x: str) -> str:
    return (x or "").strip().lower()


def fetch_inactives_raw() -> dict:
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            'Referer': 'https://www.nba.com/'
        }
        resp = requests.get(NBA_INACTIVES_URL, headers=headers, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning(f"Failed to fetch inactives: {e}")
        return {}


def fetch_injury_report_raw() -> dict:
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            'Referer': 'https://www.nba.com/'
        }
        resp = requests.get(NBA_INJURY_REPORT_URL, headers=headers, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning(f"Failed to fetch injury report: {e}")
        return {}


def scrape_espn_injuries() -> Tuple[Dict[str, str], Set[str]]:
    """Scrape ESPN NBA injury page for current injury status"""
    player_status: Dict[str, str] = {}
    starters: Set[str] = set()
    
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Referer': 'https://www.espn.com/'
        }
        resp = requests.get(ESPN_INJURY_URL, headers=headers, timeout=15)
        resp.raise_for_status()
        
        soup = BeautifulSoup(resp.text, 'html.parser')
        
        # ESPN structure: injury tables with player rows
        # Look for tables or divs containing injury information
        injury_sections = soup.find_all(['table', 'div'], class_=re.compile('injuries|injury|Table|Card'))
        
        for section in injury_sections:
            # Find player rows
            rows = section.find_all('tr')
            for row in rows:
                try:
                    cells = row.find_all(['td', 'div'])
                    if len(cells) < 2:
                        continue
                    
                    # Extract player name (usually first cell/link)
                    name_elem = cells[0].find('a') or cells[0]
                    name_text = name_elem.get_text(strip=True)
                    if not name_text:
                        continue
                    
                    # Normalize name (remove team/position if present)
                    name = name_text.split(',')[0].strip()
                    name = re.sub(r'\s+', ' ', name)
                    
                    # Extract status from cells
                    full_text = ' '.join([c.get_text(strip=True) for c in cells]).lower()
                    
                    mapped = None
                    if 'out' in full_text or 'suspended' in full_text or 'inactive' in full_text:
                        mapped = 'OUT'
                    elif 'questionable' in full_text or ' q ' in full_text:
                        mapped = 'QUESTIONABLE'
                    elif 'probable' in full_text or ' p ' in full_text:
                        mapped = 'PROBABLE'
                    elif 'available' in full_text or 'active' in full_text:
                        mapped = 'AVAILABLE'
                    
                    if name and mapped:
                        player_status[name] = mapped
                except Exception as e:
                    logger.debug(f"Error parsing ESPN row: {e}")
                    continue
        
        # Also check for specific ESPN class patterns
        if not player_status:
            # Try alternative ESPN structure
            player_divs = soup.find_all('div', class_=re.compile('player|injured|status'))
            for div in player_divs:
                try:
                    name_text = div.get_text(strip=True)
                    if len(name_text) > 3 and len(name_text) < 50:
                        # Check if it looks like a name
                        if re.match(r'^[A-Z][a-z]+ [A-Z]', name_text):
                            # Look for status indicators
                            parent = div.find_parent()
                            if parent:
                                parent_text = parent.get_text().lower()
                                if 'out' in parent_text:
                                    player_status[name_text] = 'OUT'
                                elif 'questionable' in parent_text:
                                    player_status[name_text] = 'QUESTIONABLE'
                                elif 'probable' in parent_text:
                                    player_status[name_text] = 'PROBABLE'
                except Exception:
                    continue
                
        logger.info(f"Scraped {len(player_status)} injury statuses from ESPN")
    except Exception as e:
        logger.warning(f"Failed to scrape ESPN injuries: {e}")
    
    return player_status, starters


def fetch_nba_pdf_injuries(date_str: Optional[str] = None) -> Tuple[Dict[str, str], Set[str]]:
    """Fetch and parse NBA PDF injury reports"""
    player_status: Dict[str, str] = {}
    starters: Set[str] = set()
    
    # Try pdfplumber first, fallback to PyPDF2
    try:
        import pdfplumber
        use_pdfplumber = True
    except ImportError:
        try:
            import PyPDF2
            use_pdfplumber = False
        except ImportError:
            logger.warning("Neither pdfplumber nor PyPDF2 installed. Skipping PDF parsing.")
            return player_status, starters
    
    # Format date (YYYY-MM-DD)
    if date_str is None:
        et_now = datetime.now(ZoneInfo("US/Eastern"))
        date_str = et_now.strftime('%Y-%m-%d')
    
    # Try multiple time slots (01PM, 05PM, 07PM)
    time_slots = ['01PM', '05PM', '07PM']
    
    for time_slot in time_slots:
        try:
            pdf_url = NBA_PDF_BASE_URL.format(datestr=date_str, time=time_slot)
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
                'Referer': 'https://www.nba.com/'
            }
            
            resp = requests.get(pdf_url, headers=headers, timeout=15, stream=True)
            if resp.status_code == 200:
                # Read PDF content
                if use_pdfplumber:
                    import io
                    pdf_file = io.BytesIO(resp.content)
                    with pdfplumber.open(pdf_file) as pdf:
                        text = ""
                        for page in pdf.pages:
                            text += page.extract_text() + "\n"
                else:
                    from io import BytesIO
                    pdf_file = BytesIO(resp.content)
                    pdf_reader = PyPDF2.PdfReader(pdf_file)
                    text = ""
                    for page in pdf_reader.pages:
                        text += page.extract_text() + "\n"
                
                # Parse text for player names and statuses
                lines = text.split('\n')
                current_team = None
                
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    
                    # Look for team names
                    if any(team in line.upper() for team in ['LAKERS', 'CELTICS', 'WARRIORS', 'NUGGETS', 
                                                              'HEAT', 'MAVERICKS', 'SUNS', 'BUCKS']):
                        current_team = line.strip()
                    
                    # Look for player names (pattern: FirstName LastName)
                    name_match = re.match(r'^([A-Z][a-z]+ [A-Z][a-z]+(?: [A-Z][a-z]+)?)', line)
                    if name_match:
                        name = name_match.group(1).strip()
                        
                        # Check for status indicators
                        line_lower = line.lower()
                        if 'out' in line_lower or 'inactive' in line_lower:
                            player_status[name] = 'OUT'
                        elif 'questionable' in line_lower or 'q' in line_lower:
                            player_status[name] = 'QUESTIONABLE'
                        elif 'probable' in line_lower or 'p' in line_lower:
                            player_status[name] = 'PROBABLE'
                        elif 'available' in line_lower or 'active' in line_lower:
                            player_status[name] = 'AVAILABLE'
                
                if player_status:
                    logger.info(f"Parsed {len(player_status)} injuries from NBA PDF ({time_slot})")
                    break
                    
        except Exception as e:
            logger.debug(f"Failed to fetch/parse PDF for {time_slot}: {e}")
            continue
    
    return player_status, starters


def scrape_rotowire_injuries() -> Tuple[Dict[str, str], Set[str]]:
    """Scrape Rotowire for current injury status - fallback when NBA API fails"""
    player_status: Dict[str, str] = {}
    starters: Set[str] = set()
    
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        }
        resp = requests.get(ROTOWIRE_INJURY_URL, headers=headers, timeout=15)
        resp.raise_for_status()
        
        soup = BeautifulSoup(resp.text, 'html.parser')
        
        # Rotowire structure: look for injury table rows
        injury_rows = soup.find_all('tr', class_=re.compile('injury|player'))
        for row in injury_rows:
            try:
                cells = row.find_all('td')
                if len(cells) >= 2:
                    # Player name usually in first cell or link
                    name_elem = cells[0].find('a') or cells[0]
                    name = name_elem.get_text(strip=True)
                    
                    # Status in cells (look for OUT, QUESTIONABLE, etc.)
                    full_text = ' '.join([c.get_text(strip=True) for c in cells]).lower()
                    
                    mapped = None
                    if 'out' in full_text or 'suspended' in full_text:
                        mapped = 'OUT'
                    elif 'questionable' in full_text or ' q' in full_text:
                        mapped = 'QUESTIONABLE'
                    elif 'probable' in full_text or ' p' in full_text[:3]:
                        mapped = 'PROBABLE'
                    
                    if name and mapped:
                        player_status[name] = mapped
            except Exception:
                continue
                
        logger.info(f"Scraped {len(player_status)} injury statuses from Rotowire")
    except Exception as e:
        logger.warning(f"Failed to scrape Rotowire injuries: {e}")
    
    return player_status, starters


def get_todays_status(date_str: Optional[str] = None) -> Tuple[Dict[str, str], Set[str]]:
    """
    Returns:
        player_status: { player_name: status }
        starters: set(player_name) if available
    Status is one of: OUT / QUESTIONABLE / PROBABLE / AVAILABLE
    
    Fallback chain: ESPN scraping -> NBA PDF -> NBA CDN APIs -> Rotowire
    """
    # Fallback chain: ESPN scraping -> NBA PDF -> NBA CDN APIs -> Rotowire
    player_status: Dict[str, str] = {}
    starters: Set[str] = set()
    
    # Primary: ESPN scraping (most reliable, updated frequently)
    logger.info("Trying ESPN injury page scraping...")
    scraped_status, scraped_starters = scrape_espn_injuries()
    if scraped_status:
        player_status.update(scraped_status)
        starters.update(scraped_starters)
        logger.info(f"Successfully fetched {len(player_status)} injuries from ESPN")
        return player_status, starters
    
    # Fallback 1: NBA PDF parsing (official source)
    logger.info("ESPN scraping failed, trying NBA PDF parsing...")
    pdf_status, pdf_starters = fetch_nba_pdf_injuries(date_str)
    if pdf_status:
        player_status.update(pdf_status)
        starters.update(pdf_starters)
        logger.info(f"Successfully fetched {len(player_status)} injuries from NBA PDF")
        return player_status, starters
    
    # Fallback 2: NBA CDN APIs
    logger.info("PDF parsing failed, trying NBA CDN APIs...")
    ir = fetch_injury_report_raw()
    try:
        for item in (ir.get('league', {}) or {}).get('injury', []) or []:
            name = ((item.get('firstName', '') + ' ' + item.get('lastName', '')).strip())
            status = _safe_lower(item.get('status', ''))
            mapped = 'AVAILABLE'
            if 'out' in status:
                mapped = 'OUT'
            elif 'question' in status:
                mapped = 'QUESTIONABLE'
            elif 'probable' in status:
                mapped = 'PROBABLE'
            player_status[name] = mapped
    except Exception as e:
        logger.warning(f"Unexpected injuryReport JSON structure: {e}")

    if not player_status:
        data = fetch_inactives_raw()
        try:
            league = data.get('league', {})
            games = league.get('standard', [])
            for g in games:
                for side in ['home', 'away']:
                    team = g.get(side, {})
                    for p in team.get('inactives', []) or []:
                        name = (p.get('firstName', '').strip() + ' ' + p.get('lastName', '').strip()).strip()
                        status = _safe_lower(p.get('status', ''))
                        mapped = 'OUT'
                        if 'question' in status:
                            mapped = 'QUESTIONABLE'
                        elif 'probable' in status:
                            mapped = 'PROBABLE'
                        elif 'available' in status or 'active' in status:
                            mapped = 'AVAILABLE'
                        player_status[name] = mapped

                    for s in team.get('starters', []) or []:
                        name = (s.get('firstName', '').strip() + ' ' + s.get('lastName', '').strip()).strip()
                        if name:
                            starters.add(name)
                            player_status.setdefault(name, 'AVAILABLE')
        except Exception as e:
            logger.warning(f"Unexpected inactives JSON structure: {e}")

    if player_status:
        logger.info(f"Successfully fetched {len(player_status)} injuries from NBA CDN APIs")
        return player_status, starters
    
    # Final fallback: Rotowire web scraping
    logger.info("NBA APIs failed, trying Rotowire web scraping fallback...")
    scraped_status, scraped_starters = scrape_rotowire_injuries()
    if scraped_status:
        player_status.update(scraped_status)
        starters.update(scraped_starters)
        logger.info(f"Successfully fetched {len(player_status)} injuries from Rotowire")
    else:
        logger.warning("All injury data sources failed. No injury data available.")

    return player_status, starters


def get_actives_and_outs() -> Tuple[Set[str], Set[str]]:
    status_map, starters = get_todays_status()
    outs = {n for n, s in status_map.items() if s == 'OUT'}
    # Best-effort ACTIVE set: union of starters and anyone explicitly available
    actives = set(starters)
    actives.update({n for n, s in status_map.items() if s in ('AVAILABLE', 'PROBABLE')})
    return actives, outs


if __name__ == "__main__":
    actives, outs = get_actives_and_outs()
    print(f"Actives: {len(actives)} | Outs: {len(outs)}")
    # Print a few
    for n in list(sorted(actives))[:10]:
        print("ACTIVE:", n)
    for n in list(sorted(outs))[:10]:
        print("OUT:", n)


