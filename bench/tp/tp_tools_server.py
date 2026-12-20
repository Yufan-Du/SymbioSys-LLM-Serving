#!/usr/bin/env python3
"""TravelPlanner tool service (used by the AFlow TravelTools operator and the SymbioSys executor).
Runs with the TravelPlanner venv ($SYMBIOSYS_WORK/venvs/travelplanner) and loads the OFFICIAL tool classes
(tools/{flights,accommodations,restaurants,attractions,googleDistanceMatrix,cities}/apis.py) over the same database that the
official two-stage ReAct agent uses. Each action string in the official ReAct syntax (e.g. FlightSearch[A, B, 2022-03-16]) is
parsed with the official regex (agents/tool_agents.py parse_action) and executed with the SAME argument validation, call and
observation formatting as ReactAgent.step (tool_agents.py:273-409; error strings verbatim). No LLM is involved. NotebookWrite and
Planner are NOT offered: they are the ReAct agent's scratchpad/planner tools; in an AFlow workflow the graph code holds the data.
API: GET /health ; POST /act {"action": "<Type>[<args>]"} -> {"action","type","state","observation"}
usage: tp_tools_server.py [port=8096]"""
import os, sys, json, re
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK", os.path.join(ROOT, "work"))
REPO = os.path.join(WORK, "upstream", "TravelPlanner")
os.chdir(os.path.join(REPO, "agents"))            # official tools use paths relative to agents/ (../database/...)
sys.path.insert(0, REPO)
import importlib
from pandas import DataFrame
TOOLS = {n: getattr(importlib.import_module(f"tools.{n}.apis"), n[0].upper() + n[1:])()
         for n in ["flights", "attractions", "accommodations", "restaurants", "googleDistanceMatrix", "cities"]}
CITY_SET = open("../database/background/citySet.txt").read().strip().split("\n")   # ReactAgent(city_file_path=...) default
INVALID = ("Invalid Action. Valid Actions are FlightSearch[Departure City, Destination City, Date] / AccommodationSearch[City] / "
           "RestaurantSearch[City] / AttractionSearch[City] / GoogleDistanceMatrix[Origin, Destination, Mode] / CitySearch[State].")


class DateError(Exception):
    pass


def parse_action(string):                          # verbatim tool_agents.parse_action
    m = re.match(r'^(\w+)\[(.+)\]$', string)
    return (m.group(1), m.group(2)) if m else (None, None)


def validate_date_format(date_str):                # verbatim
    if not re.match(r'^\d{4}-\d{2}-\d{2}$', date_str):
        raise DateError
    return True


def validate_city_format(city_str, city_set):      # verbatim
    if city_str not in city_set:
        raise ValueError(f"{city_str} is not valid city in {str(city_set)}.")
    return True


def to_string(data):                               # verbatim
    if data is not None:
        return data.to_string(index=False) if type(data) == DataFrame else str(data)
    return str(None)


OTHER = {"FlightSearch": "Illegal Flight Search. Please try again.", "AttractionSearch": "Illegal Attraction Search. Please try again.",
         "AccommodationSearch": "Illegal Accommodation Search. Please try again.", "RestaurantSearch": "Illegal Restaurant Search. Please try again.",
         "CitySearch": "Illegal City Search. Please try again.", "GoogleDistanceMatrix": "Illegal GoogleDistanceMatrix. Please try again."}


def act(action):
    """One official ReAct action -> (type, state, observation); branches mirror ReactAgent.step."""
    action = (action or "").strip()
    t, arg = parse_action(action)
    if t not in OTHER:
        return t, "invalidAction", INVALID
    try:
        if t == "FlightSearch":
            a = arg.split(', ')
            try:
                validate_date_format(a[2]); validate_city_format(a[0], CITY_SET); validate_city_format(a[1], CITY_SET)
            except DateError:
                return t, "Illegal args. DateError", f"'{a[2]}' is not in the format YYYY-MM-DD"
            return t, "Successful", str(to_string(TOOLS["flights"].run(a[0], a[1], a[2])))
        if t in ("AttractionSearch", "AccommodationSearch", "RestaurantSearch"):
            key = {"AttractionSearch": "attractions", "AccommodationSearch": "accommodations", "RestaurantSearch": "restaurants"}[t]
            validate_city_format(arg, CITY_SET)
            obs = to_string(TOOLS[key].run(arg))
            return t, "Successful", (obs.strip() if t == "RestaurantSearch" else obs.strip('\n').strip())
        if t == "CitySearch":
            return t, "Successful", to_string(TOOLS["cities"].run(arg)).strip()
        a = arg.split(', ')                        # GoogleDistanceMatrix (official: any exception -> generic message)
        return t, "Successful", to_string(TOOLS["googleDistanceMatrix"].run(a[0], a[1], a[2]))
    except ValueError as e:
        if t == "GoogleDistanceMatrix":
            return t, "Illegal args. Other Error", OTHER[t]
        return t, ("Illegal args. State Error" if t == "CitySearch" else "Illegal args. City Error"), str(e)
    except Exception:
        return t, "Illegal args. Other Error", OTHER[t]


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.startswith("/health"):
            return self._send(200, {"ok": True, "tools": sorted(TOOLS), "n_cities": len(CITY_SET)})
        self._send(404, {})
    def do_POST(self):
        if not self.path.startswith("/act"):
            return self._send(404, {})
        n = int(self.headers.get("Content-Length") or 0)
        a = json.loads(self.rfile.read(n) or b"{}").get("action", "")
        t, st, obs = act(a)
        self._send(200, {"action": a, "type": t, "state": st, "observation": obs})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8096
    ThreadingHTTPServer.daemon_threads = True
    print(f"tp_tools_server on 127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
