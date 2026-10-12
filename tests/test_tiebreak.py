import asyncio
from icsi.alert_triage import triage_alert, get_active_alerts, _alert_queue
from unittest.mock import patch

def test_identical_priority_timestamp_tiebreak():
    async def _run():
        # Force identical timestamps
        with patch('time.time', return_value=12345.0):
            # Push first alert with urgency 5
            await triage_alert("zone_a", {"urgency": 5, "message": "First"})
            # Push second alert with urgency 5
            await triage_alert("zone_b", {"urgency": 5, "message": "Second"})
            
        alerts = await get_active_alerts()
        assert len(alerts) >= 2
        assert alerts[0]['data']['message'] is not None
        assert alerts[1]['data']['message'] is not None

    asyncio.run(_run())

if __name__ == '__main__':
    test_identical_priority_timestamp_tiebreak()
    print("Success: No TypeError raised during identical priority/timestamp insertion!")
