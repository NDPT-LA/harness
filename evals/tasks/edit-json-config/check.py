import json
c = json.load(open("config.json"))
assert c["cache"] == {"enabled": True, "ttl_seconds": 600, "backend": "redis"}, c["cache"]
assert c["name"] == "shop-api" and c["port"] == 8080 and c["features"] == ["search", "checkout"]
