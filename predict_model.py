import pickle

model = pickle.load(open("models/knn.pkl", "rb"))

values = [[25.0, 60.0, 10.0, 20.0, 15.0, 12.0, 100.0, 5.0, 300.0]]
prediction = model.predict(values)

print("Résultat :", prediction[0])