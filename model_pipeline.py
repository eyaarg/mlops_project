
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def prepare_data(file_path):
    """
    Charge et prépare les données pour le Machine Learning.
    """

    # 1. Charger le dataset
    df = pd.read_csv(file_path)

    print("Dataset chargé avec succès")
    print("Dimensions du dataset :", df.shape)

    # 2. Supprimer les colonnes inutiles
    df = df.drop(
        columns=["RowNumber", "CustomerId", "Surname"],
        errors="ignore"
    )

    # 3. Séparer les variables explicatives et la cible
    X = df.drop("Exited", axis=1)
    y = df["Exited"]

    # 4. Identifier les colonnes catégorielles
    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    # 5. Identifier les colonnes numériques
    numerical_features = X.select_dtypes(
        exclude=["object"]
    ).columns.tolist()

    # 6. Diviser les données en train et test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Préparation des données terminée")
    print("Taille de X_train :", X_train.shape)
    print("Taille de X_test :", X_test.shape)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        categorical_features,
        numerical_features
    )


def train_model(
    X_train,
    y_train,
    categorical_features,
    numerical_features
):
    """
    Construit et entraîne le modèle de classification.
    """

    # 1. Prétraitement des données
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "num",
                "passthrough",
                numerical_features
            )
        ]
    )

    # 2. Création du pipeline
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42
                )
            )
        ]
    )

    # 3. Entraînement
    model.fit(X_train, y_train)

    print("Entraînement du modèle terminé")

    return model


def evaluate_model(model, X_test, y_test):
    """
    Évalue les performances du modèle.
    """

    # 1. Prédictions
    y_pred = model.predict(X_test)

    # 2. Calcul de l'accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy :", accuracy)

    # 3. Rapport de classification
    print("\nClassification Report :")
    print(classification_report(y_test, y_pred))

    # 4. Matrice de confusion
    print("\nConfusion Matrix :")
    print(confusion_matrix(y_test, y_pred))

    return accuracy


def save_model(model, file_path):
    """
    Sauvegarde le modèle entraîné.
    """

    joblib.dump(model, file_path)

    print("Modèle sauvegardé :", file_path)


def load_model(file_path):
    """
    Charge un modèle déjà sauvegardé.
    """

    model = joblib.load(file_path)

    print("Modèle chargé avec succès")

    return model

