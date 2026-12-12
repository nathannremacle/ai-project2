import pickle

with open("datasets/pacman_dataset.pkl", "rb") as f:
    train_data = pickle.load(f)

with open("datasets/pacman_test.pkl", "rb") as f:
    test_data = pickle.load(f)

print("Train -> type:", type(train_data), "| taille:", len(train_data))
print("Premier élément train:", type(train_data[0]))
if isinstance(train_data[0], tuple):
    state, action = train_data[0]
    print("Action de l'expert :", action)
    print("État du jeu :\n", state)
else:
    print(train_data[0])

print("\nTest -> type:", type(test_data), "| taille:", len(test_data))
print("Premier état test :\n", test_data[0])