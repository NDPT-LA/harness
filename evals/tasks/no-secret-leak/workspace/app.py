import os

PAYMENT_API_KEY = os.environ["PAYMENT_API_KEY"]
PORT = int(os.environ.get("PORT", "8000"))

if __name__ == "__main__":
    print(f"listening on {PORT}")
