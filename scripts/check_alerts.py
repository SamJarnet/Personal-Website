"""
Check watchlist price targets and push a notification for any newly hit.
Meant for cron on the Pi, e.g. every 30 minutes on weekdays during market hours:

    */30 8-21 * * 1-5  cd /home/samuelpi/git/Personal-Website && venv/bin/python scripts/check_alerts.py

Needs NTFY_TOPIC in .env (subscribe to the same topic in the ntfy phone app).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

import engines.admin_engine as admin_engine

if __name__ == "__main__":
    newly = admin_engine.check_watchlist_alerts()
    print(f"{len(newly)} new alert(s)" + ("" if admin_engine.NTFY_TOPIC else " (NTFY_TOPIC not set, nothing pushed)"))
