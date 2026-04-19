from pymongo import MongoClient
client = MongoClient("mongodb://localhost:27017/")
db = client["ImageMatching"]
collection = db["ImageIdentification"]

def insert_data(data):
    collection.insert_one(data)

def get_all_data():
    return list(collection.find({}, {"_id": 0}))
