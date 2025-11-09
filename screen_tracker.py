import time
import psutil
import pygetwindow as gw
import pandas as pd
from datetime import datetime
import os

LOG_FILE = "data/logs/screen_activity_log.csv"

def get_active_window_info():
    try:
        window = gw.getActiveWindow()
        if window:
            title = window.title
            process_name = window.title.split(" - ")[-1]  # Fallback extraction
            return process_name, title
        return None, None
    except:
        return None, None


def log_activity():
    os.makedirs("data/logs", exist_ok=True)

    if not os.path.exists(LOG_FILE):
        df = pd.DataFrame(columns=["timestamp", "application", "window_title"])
        df.to_csv(LOG_FILE, index=False)

    while True:
        app, title = get_active_window_info()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if app and title:
            df = pd.DataFrame([[timestamp, app, title]], columns=["timestamp", "application", "window_title"])
            df.to_csv(LOG_FILE, mode='a', header=False, index=False)

        time.sleep(5)  # log every 5 seconds
