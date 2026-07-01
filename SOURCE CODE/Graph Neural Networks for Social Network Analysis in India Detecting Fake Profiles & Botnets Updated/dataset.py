import pandas as pd
import numpy as np

np.random.seed(42)

rows = 1500

data = {
    "Account_Age": np.random.randint(1, 3000, rows),
    "Gender": np.random.choice(["Male", "Female"], rows),
    "User_Age": np.random.randint(13, 70, rows),
    "Link_Desc": np.random.choice(["Short", "Medium", "Long"], rows),
    "Status_Count": np.random.randint(0, 5000, rows),
    "Friend_Count": np.random.randint(0, 8000, rows),
    "internet": np.random.choice(["Low", "Medium", "High"], rows),
    "gettask": np.random.choice(["Yes", "No"], rows),
    "changewifis": np.random.choice(["Yes", "No"], rows),
    "same_friend_ratio": np.round(np.random.uniform(0, 1, rows), 2),
    "activity_similarity": np.round(np.random.uniform(0, 1, rows), 2),
    "account_creation_gap": np.random.randint(0, 365, rows),
    "content_duplication": np.round(np.random.uniform(0, 1, rows), 2),
    "cluster_id": np.random.randint(0, 20, rows),
    "class_label": np.random.choice([0, 1, 2], rows, p=[0.3, 0.4, 0.3])
}

df = pd.DataFrame(data)
file_path = "botnet_fake_genuine_dataset_1500.csv"
df.to_csv(file_path, index=False)

file_path
