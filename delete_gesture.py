import pickle
import os

filepath = 'data/gesture_data.pkl'

if not os.path.exists(filepath):
    print("No dataset found!")
    exit()

with open(filepath, 'rb') as f:
    data_dict = pickle.load(f)

# Replace with the exact gesture label you want to remove
gesture_to_remove = 'help'  

filtered_data = []
filtered_labels = []

removed_count = 0
for sample, label in zip(data_dict['data'], data_dict['labels']):
    if label == gesture_to_remove:
        removed_count += 1
    else:
        filtered_data.append(sample)
        filtered_labels.append(label)

if removed_count == 0:
    print(f"Gesture '{gesture_to_remove}' not found in dataset.")
else:
    with open(filepath, 'wb') as f:
        pickle.dump({'data': filtered_data, 'labels': filtered_labels}, f)
    print(f"Removed {removed_count} samples of '{gesture_to_remove}'.")
    print(f"Remaining total samples: {len(filtered_labels)}")