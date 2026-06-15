"""Weather lookup tool backed by wttr.in (free, no API key required).

Calls ``https://wttr.in/{city}?format=j1`` and summarizes the current
conditions. All network and parsing errors are caught and returned as strings.
"""

from __future__ import annotations

import requests

# wttr.in JSON endpoint; {city} is URL-substituted at call time.
_WTTR_URL = "https://wttr.in/{city}?format=j1"
_TIMEOUT_SECONDS = 10


def get_weather(args: dict | None = None) -> str:
    """Look up current weather for a city via wttr.in.

    Args:
        args: Dict with a required ``"city"`` key, e.g. ``{"city": "London"}``.

    Returns:
        A summary of temperature, condition, and humidity, or an error message.
    """
    city = (args or {}).get("city", "").strip()
    if not city:
        return "Error: no city provided. Pass a 'city' argument."

    try:
        response = requests.get(
            _WTTR_URL.format(city=city), timeout=_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        return f"Error fetching weather for '{city}': {exc}"
    except ValueError as exc:  # JSON decode failed (e.g. wttr.in returned HTML)
        return f"Error reading weather data for '{city}': {exc}"

    try:
        current = data["current_condition"][0]
        temp_c = current["temp_C"]
        feels_c = current["FeelsLikeC"]
        condition = current["weatherDesc"][0]["value"]
        humidity = current["humidity"]
    except (KeyError, IndexError) as exc:
        return f"Error parsing weather data for '{city}': missing field {exc}"

    return (
        f"Weather in {city}: {condition}, {temp_c}°C "
        f"(feels like {feels_c}°C), humidity {humidity}%."
    )


# --- Tool schema (OpenAI function-calling format) ---------------------------
GET_WEATHER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city (temperature, condition, humidity).",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name, e.g. 'London' or 'New York'.",
                }
            },
            "required": ["city"],
        },
    },
}

# Registered by main.py at startup: (name, func, schema).
TOOLS = [
    {"name": "get_weather", "func": get_weather, "schema": GET_WEATHER_SCHEMA},
]
