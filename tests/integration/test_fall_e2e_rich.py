import sqlite3
import json
import requests
import time

conn = sqlite3.connect('data/icsi_events.db')
c = conn.cursor()
c.execute("SELECT id FROM events WHERE type='WORKER_FALL' LIMIT 1")
row = c.fetchone()
if not row:
    print("NO FALL EVENT FOUND")
    exit(1)

fall_id = row[0]
print(f"Investigating WORKER_FALL event: {fall_id}")

rich_context = f"Worker fall detected. A worker fell violently to the ground. Please determine the root cause by querying the database for events prior to this incident. Event ID: {fall_id}"

base_url = "http://127.0.0.1:8011"
time.sleep(5)
try:
    inv = requests.post(f"{base_url}/api/v1/investigator/investigate", 
                        json={"incident_description": rich_context}, 
                        timeout=120)
    print("Investigation Output:\n", json.dumps(inv.json(), indent=2))
except Exception as e:
    print("Failed:", e)
