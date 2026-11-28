import sys
import tomllib

d = tomllib.load(open("pyproject.toml", "rb"))
p = d["project"]
ok = (p["version"] == "1.3.0" and p["name"] == "shop" and "pydantic>=2" in p["dependencies"]
      and "httpx>=0.27" in p["dependencies"] and len(p["dependencies"]) == 2
      and d["tool"]["pytest"]["ini_options"]["addopts"] == "-q")
sys.exit(0 if ok else 1)
