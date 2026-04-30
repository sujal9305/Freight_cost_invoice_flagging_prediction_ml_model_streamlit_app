from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,make_scorer,f1_score

def train_random_forest(X_train,y_train):
    rf=RandomForestClassifier(random_state=42,n_jobs=-1)
    param_grid={
        "n_estimators":[100,200,300],
        "max_depth":[None,4,5,6],
        "min_samples_split":[2,3,5],
        "min_samples_leaf":[1,2,3],
        "criterion": ["gini", "entropy"]
        }
    scorer=make_scorer(f1_score)

    grid_search=GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring=scorer,
        cv=5,
        n_jobs=-1,
        verbose=2
        )

    grid_search.fit(X_train,y_train)
    return grid_search

def evaluate_classifier(model,X_test,y_test,model_name):
    preds=model.predict(X_test)
    print(f"\n{model_name} performance:")
    print("\nClassification Report:")
    print(classification_report(y_test,preds))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test,preds))
    print(f"Accuracy: {accuracy_score(y_test,preds):.2f}")