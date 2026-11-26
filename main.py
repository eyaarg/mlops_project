import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)


def main():

    # Arguments CLI
    parser = argparse.ArgumentParser(
        description="Churn Prediction ML Pipeline"
    )

    parser.add_argument(
        "--data",
        type=str,
        default="Churn_Modelling.csv",
        help="Chemin du dataset"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="churn_model.joblib",
        help="Chemin de sauvegarde du modèle"
    )

    args = parser.parse_args()

    # 1. Préparation des données
    X_train, X_test, y_train, y_test, cat_features, num_features = (
        prepare_data(args.data)
    )

    # 2. Entraînement
    model = train_model(
        X_train,
        y_train,
        cat_features,
        num_features
    )

    # 3. Évaluation
    accuracy = evaluate_model(
        model,
        X_test,
        y_test
    )

    print("Performance finale :", accuracy)

    # 4. Sauvegarde
    save_model(model, args.model)

    # 5. Chargement
    loaded_model = load_model(args.model)

    # 6. Prédictions
    predictions = loaded_model.predict(X_test.head(5))

    print("\nPremières prédictions :")
    print(predictions)


if __name__ == "__main__":
    main()
