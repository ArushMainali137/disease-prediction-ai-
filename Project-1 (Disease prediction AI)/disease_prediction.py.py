from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Training data for three symptoms and disease label
X = [
    [1, 1, 1],
    [0, 1, 1],
    [1, 1, 0],
    [1, 0, 1],
    [0, 0, 0],
    [1, 1, 1],
    [0, 0, 0],
    [0, 1, 0]
]

y = [
    "Flu",
    "Cold",
    "Flu",
    "Cold",
    "Healthy",
    "Flu",
    "Healthy",
    "Cold"
]

solutions = {
    "Flu": "Rest, drink fluids, take paracetamol.",
    "Cold": "Warm fluids, rest, vitamin C", 
    "Healthy": "No treatment needed."
}
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier()
model.fit(x_train, y_train)
predictions = model.predict(x_test)


def ask_symptom(prompt):
    while True:
        value = input(prompt).strip().lower()
        if value in ("yes"):
            return 1
        if value in ("no"):
            return 0
        print("Please enter yes/no.")

print("\nEnter symptoms for a new patient:")
new_patient = [
    ask_symptom("Fever: "),
    ask_symptom("Cough: "),
    ask_symptom("Fatigue: ")
]

prediction = model.predict([new_patient])[0]
print("\nPredicted disease:", prediction)
print("Suggested solution:", solutions.get(prediction, "No solution available."))
accuracy = accuracy_score(y_test, predictions)
print("\nModel accuracy on test set:", accuracy)


