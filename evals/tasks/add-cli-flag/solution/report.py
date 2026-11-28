import argparse
import json

SALES = [("hanoi", 120), ("danang", 80), ("hanoi", 30)]


def totals():
    out = {}
    for city, amount in SALES:
        out[city] = out.get(city, 0) + amount
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.json:
        print(json.dumps(totals(), sort_keys=True))
        return
    for city, total in sorted(totals().items()):
        print(f"{city}: {total}")


if __name__ == "__main__":
    main()
