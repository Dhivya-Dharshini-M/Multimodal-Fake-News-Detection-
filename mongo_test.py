from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017/")
db = client["fake_news_db"]

print("Connected to MongoDB")

test = db["test_collection"]
test.insert_one({"msg": "MongoDB Connected Successfully"})

print("Inserted:", test.find_one())
