import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


st.set_page_config(page_title="Projet 2 - Qualité de l'air", layout="wide")

st.sidebar.title("Projet 2 - Qualité de l'air")
menu = st.sidebar.selectbox(
    "Navigation",
    ["Accueil", "Données", "Apprentissage", "Prédiction"]
)


if menu == "Accueil":

    st.markdown(
        """
        <div style='text-align:center'>
        <h1 style='color:blue'>Prédiction de la qualité de l'air</h1>
        <p style='font-size:18px;'>Application de classification avec Streamlit et Flask</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("### Objectifs du projet")
    st.write("- Charger le dataset de pollution")
    st.write("- Entraîner plusieurs modèles de classification")
    st.write("- Comparer les performances des modèles")
    st.write("- Prédire la qualité de l'air à partir de nouvelles valeurs")

    st.info("Utilisez le menu à gauche pour naviguer dans l'application.")


elif menu == "Données":

    st.header("Affichage des données")

    try:
        data = pd.read_csv("pollution.csv")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Les 10 premières lignes")
            st.dataframe(data.head(10))

        with col2:
            st.subheader("Les 10 dernières lignes")
            st.dataframe(data.tail(10))

        st.subheader("Dimensions du dataset")
        st.write(f"Nombre de lignes : {data.shape[0]}")
        st.write(f"Nombre de colonnes : {data.shape[1]}")

        st.subheader("Types des données")
        st.write(data.dtypes)

        st.subheader("Statistiques descriptives")
        st.write(data.describe())

        st.subheader("Valeurs manquantes")
        st.write(data.isnull().sum())

    except:
        st.error("Erreur de lecture du fichier pollution.csv")


elif menu == "Apprentissage":

    st.header("Comparaison des modèles")

    try:
        results = pd.read_csv("results.csv")
        data = pd.read_csv("pollution.csv").dropna()

        st.subheader("Tableau des résultats")
        st.dataframe(results)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Graphique Accuracy")
            fig1, ax1 = plt.subplots()
            ax1.bar(results["Modele"], results["Accuracy"])
            ax1.set_xlabel("Modèles")
            ax1.set_ylabel("Accuracy")
            ax1.set_title("Comparaison Accuracy")
            st.pyplot(fig1)

        with col2:
            st.subheader("Graphique F1-score")
            fig2, ax2 = plt.subplots()
            ax2.bar(results["Modele"], results["F1_score"])
            ax2.set_xlabel("Modèles")
            ax2.set_ylabel("F1-score")
            ax2.set_title("Comparaison F1-score")
            st.pyplot(fig2)

        st.subheader("Meilleur modèle selon Accuracy")
        best_model = results.loc[results["Accuracy"].idxmax()]
        st.success(f"Le meilleur modèle est : {best_model['Modele']} avec Accuracy = {best_model['Accuracy']:.3f}")

        st.subheader("Matrice de confusion")

        model_choice = st.selectbox(
            "Choisir un modèle pour afficher la matrice de confusion",
            ["knn", "tree", "forest", "logistic", "svm", "nb"]
        )

        model = pickle.load(open(f"models/{model_choice}.pkl", "rb"))

        dataML = data.values
        X = dataML[:, :-1]
        Y = dataML[:, -1]

        y_pred = model.predict(X)

        fig_cm, ax_cm = plt.subplots()
        cm = confusion_matrix(Y, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax_cm)
        st.pyplot(fig_cm)

    except:
        st.error("Veuillez exécuter train_models.py d'abord")



elif menu == "Prédiction":

    st.header("Prédiction de la qualité de l'air")

    model_name = st.selectbox(
        "Choisir un modèle",
        ["knn", "tree", "forest", "logistic", "svm", "nb"]
    )

    try:
        model = pickle.load(open(f"models/{model_name}.pkl", "rb"))
        data = pd.read_csv("pollution.csv")
        features = data.columns[:-1]

        st.subheader("Entrer les valeurs des capteurs")

        col1, col2 = st.columns(2)
        inputs = []

        half = len(features) // 2

        with col1:
            for col in features[:half]:
                val = st.number_input(f"{col}", value=0.0, format="%.2f")
                inputs.append(val)

        with col2:
            for col in features[half:]:
                val = st.number_input(f"{col}", value=0.0, format="%.2f")
                inputs.append(val)

        if st.button("Prédire"):
            prediction = model.predict([inputs])

            labels = {
                0: "Bonne",
                1: "Modérée",
                2: "Mauvaise",
                3: "Dangereuse"
            }

            result = labels.get(prediction[0], prediction[0])

            st.success(f"Qualité de l'air prédite : {result}")

    except:
        st.error("Erreur lors du chargement du modèle ou du fichier")