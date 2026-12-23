"""Canned backend answers for the scripted suite cases (replays never call a real model)."""

DEFAULT_RULES = [
    {"match": ["train", "leeds"], "delay": 6, "content": "The 14:42 to Leeds leaves from platform 9 and costs 37 pounds 60."},
    {"match": ["order", "status"], "delay": 12, "content": "Order QZ-4471 shipped on Tuesday with courier Halvorsen, arriving Friday."},
    {"match": ["weather", "bergen"], "delay": 4, "content": "Bergen tomorrow: 11 degrees, rain until 3 pm, wind 28 kilometres per hour."},
    {"match": ["phone", "dentist"], "delay": 8, "content": "Doctor Imogen Varga's practice is on 020 7946 0153, open until half past five."},
    {"match": ["square root", "7921"], "delay": 3, "content": "The square root of 7921 is 89."},
    {"match": ["invoice"], "delay": 5, "fail": "not_found", "content": "I could not find any invoice matching that description."},
    {"match": ["flight"], "delay": 5, "fail": "http500"},
    {"match": ["stock"], "delay": 5, "fail": "timeout"},
    {"match": ["recipe"], "delay": 5, "fail": "malformed"},
]
FALLBACK = {"delay": 5, "content": "Mock backend: no rule matched this request, so there is no result."}
