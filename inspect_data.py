# import json
# with open("data/train.jsonl", "r", encoding= "utf-8") as file:
#     for i in range(5):
#         line = file.readline()

#         if not line:
#             break

#         record = json.loads(line)
#         print(f"\nrecord{i+1}")
#         print("text:",record["text"])
#         print("label:", record["label"])
#         print("label text:", record["label_text"])


import json

label_counts = {}
with open("data/test.jsonl", "r", encoding= "utf-8") as file:
    for line in file:
 
        record= json.loads(line)
        label = record["label_text"]

        if label not in label_counts:
            label_counts[label] = 0

        label_counts[label] += 1

print(label_counts)