def get_causal_graph():
    """
    Returns the DoWhy DOT string representing our assumed causal structure.
    """
    edges = [
        # time_of_day -> crowding: shifts have different staffing levels (e.g. night shift is sparse)
        "time_of_day -> crowding;",
        
        # time_of_day -> high_speed: operators might drive faster during night shifts to hit quotas
        "time_of_day -> high_speed;",
        
        # zone -> crowding: break areas are crowded, storage aisles are sparse
        "zone -> crowding;",
        
        # zone -> high_speed: narrow aisles force slower speeds, open floors allow higher speeds
        "zone -> high_speed;",
        
        # crowding -> near_miss_count: more workers in a zone naturally increases random proximity events
        "crowding -> near_miss_count;",
        
        # high_speed -> near_miss_count: higher machine speed reduces stopping time, causing near-misses
        "high_speed -> near_miss_count;"
    ]
    return "digraph { " + " ".join(edges) + " }"
