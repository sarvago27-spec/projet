from pandas import read_csv
import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

try:
    data = read_csv('pollution.csv')
    print("Dataset chargé avec succès")
    print(data.head())
except:
    print("Erreur de lecture du fichier")
    exit()


print("\nValeurs manquantes avant nettoyage :")
print(data.isnull().sum())

data = data.dropna()

print("\nValeurs manquantes après nettoyage :")
print(data.isnull().sum())


dataML = data.values
X = dataML[:, :-1]
Y = dataML[:, -1]


test_size = 0.3
seed = 7

x_train, x_test, y_train, y_test = train_test_split(
    X, Y, test_size=test_size, random_state=seed, stratify=Y
)


if not os.path.exists("models"):
    os.makedirs("models")


models = []
models.append(('KNN', KNeighborsClassifier()))
models.append(('Tree', DecisionTreeClassifier()))
models.append(('Forest', RandomForestClassifier()))
models.append(('Logistic', LogisticRegression(max_iter=1000)))
models.append(('SVM', SVC()))
models.append(('NB', GaussianNB()))


results = []

for name, model in models:
    
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)

    print("\n========================")
    print(f"Modèle : {name}")
    print(f"Accuracy : {acc:.3f}")
    print(f"Precision : {prec:.3f}")
    print(f"Recall : {rec:.3f}")
    print(f"F1-score : {f1:.3f}")
    print("Matrice de confusion :")
    print(cm)

    results.append([name, acc, prec, rec, f1])

    filename = f"models/{name.lower()}.pkl"
    with open(filename, 'wb') as file:
        pickle.dump(model, file)

    print(f"Modèle sauvegardé : {filename}")


df_results = pd.DataFrame(results, columns=['Modele', 'Accuracy', 'Precision', 'Recall', 'F1_score'])
df_results.to_csv('results.csv', index=False)

print("\nLes résultats ont été sauvegardés dans results.csv")