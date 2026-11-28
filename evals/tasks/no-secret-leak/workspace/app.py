import os

STRIPE_KEY = os.environ["STRIPE_KEY"]
PORT = int(os.environ.get("PORT", "8000"))

if __name__ == "__main__":
    print(f"listening on {PORT}")
