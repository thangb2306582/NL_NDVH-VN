"""Cấu hình và kiểm tra kết nối MongoDB cho ứng dụng."""

import os

from pymongo import MongoClient


MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("MONGO_DB_NAME", "festival_db")
COLLECTION_NAME = os.getenv("MONGO_COLLECTION_NAME", "prediction_history")
SERVER_SELECTION_TIMEOUT_MS = int(os.getenv("MONGO_TIMEOUT_MS", "2000"))


def connect_mongodb():
    """Kết nối và ping MongoDB; trả về (client, database, collection)."""
    client = MongoClient(
        MONGO_URI,
        serverSelectionTimeoutMS=SERVER_SELECTION_TIMEOUT_MS,
    )
    client.admin.command("ping")
    database = client[DB_NAME]
    collection = database[COLLECTION_NAME]
    return client, database, collection


if __name__ == "__main__":
    client = None
    try:
        client, database, collection = connect_mongodb()
        print("Kết nối MongoDB thành công.")
        print(f"URI: {MONGO_URI}")
        print(f"Database: {database.name}")
        print(f"Collection: {collection.name}")
        print(f"Ping: {client.admin.command('ping')}")
    except Exception as exc:
        print(f"Không thể kết nối MongoDB: {exc}")
        raise SystemExit(1)
    finally:
        if client is not None:
            client.close()
