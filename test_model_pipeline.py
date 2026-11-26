
import os
import tempfile

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)


def test_pipeline_functions():

    print("\n========== TEST 1 : prepare_data ==========")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        cat_features,
        num_features
    ) = prepare_data("Churn_Modelling.csv")

    assert len(X_train) == 8000
    assert len(X_test) == 2000
    assert len(y_train) == 8000
    assert len(y_test) == 2000

    print("TEST prepare_data : OK")

    print("\n========== TEST 2 : train_model ==========")

    model = train_model(
        X_train,
        y_train,
        cat_features,
        num_features
    )

    assert hasattr(model, "predict")

    print("TEST train_model : OK")

    print("\n========== TEST 3 : evaluate_model ==========")

    accuracy = evaluate_model(
        model,
        X_test,
        y_test
    )

    assert 0 <= accuracy <= 1

    print("TEST evaluate_model : OK")

    print("\n========== TEST 4 : save_model ==========")

    with tempfile.TemporaryDirectory() as temp_dir:

        model_path = os.path.join(
            temp_dir,
            "test_model.joblib"
        )

        save_model(model, model_path)

        assert os.path.exists(model_path)

        print("TEST save_model : OK")

        print("\n========== TEST 5 : load_model ==========")

        loaded_model = load_model(model_path)

        assert hasattr(loaded_model, "predict")

        predictions = loaded_model.predict(X_test.head(5))

        assert len(predictions) == 5

        print("TEST load_model : OK")

    print("\n========================================")
    print("TOUS LES TESTS SONT RÉUSSIS !")
    print("========================================")


if __name__ == "__main__":
    test_pipeline_functions()
